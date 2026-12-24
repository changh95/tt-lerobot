// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (DM05_VISION) TRISC v2:
//   - 2-cam batched single pass (ct=1, RPB=8 -> nsub=1 on ALL 27L SigLIP matmuls!)
//   - ROW_MOP=true + k_steps + LoFi on SigLIP matmuls + LoFi ELWADD bias add (zero HiFi4 CST_IDENT!)
//   - Hoisted LREG12-14 deg-4 Horner GELU + fast rsqrt + fast recip
//   - 96-core 2-row blocked ROW_MOP FlashAttn (ct=4,rt=2 Q@K^T + fused ct=3,rt=2 P@V & ct=1,rt=2 P@ONES + VectorMode::C merge!)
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
#include "dv_defs.hpp"

using namespace dm05;
using namespace dv;

namespace {

constexpr uint32_t EPS_S = get_compile_time_arg_val(CT_EPS_S);
constexpr uint32_t INV_SD = get_compile_time_arg_val(CT_INV_SD);
constexpr uint32_t INV_SD32 = get_compile_time_arg_val(CT_INV_SD32);

#ifdef DM05_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(DM05_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity SIG_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#ifdef DV_ATT_LOFI
constexpr MathFidelity ATT_FID = MathFidelity::LoFi;
#elif defined(DM05_ATT_FID)
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(DM05_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::dm_gelu_deg4_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dm_gelu_deg4, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::dm_exp21_hoist_init)); }
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dm_exp21_hoist, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::dm_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dm_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::dm_rsqrt_fast_init)); }
ALWI void fast_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dm_rsqrt_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

DM_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
DM_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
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
    uint32_t kind, what, mode, rpb, kt, piece, np, ct, epi, wbf16, in0_8, out_8, w_slots, nitems;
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

DM_OS void mm_r(const TOp& o) {
    const uint32_t rp = o.rpb, ct = o.ct, nt = ct * rp, kt = o.kt, pc = o.piece, nq = kt / pc;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t ocb = o.out_8 ? CB_O8 : CB_O16;
    const uint32_t n16 = (o.epi == E_POS) ? nt : (o.epi == E_NONE ? 0u : ct);
    const uint32_t n32 = (o.epi == E_RES_BIAS) ? nt : 0u;
    const bool use_lofi = (o.what != W_PATCH && o.what != W_PROJ);

    for (uint32_t s = 0; s < o.np; ++s) {
        if (n16) cb_wait_front(CB_S16, n16);
        if (n32) cb_wait_front(CB_S32, n32);
        tile_regs_acquire();
        if (o.epi == E_POS) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t i = 0; i < nt; ++i) {
                copy_tile(CB_S16, i, i);
            }
        } else if (o.epi == E_BIAS || o.epi == E_BIAS_GELU) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                for (uint32_t t = 0; t < ct; ++t) {
                    copy_tile(CB_S16, t, ct * r + t);
                }
            }
        } else if (o.epi == E_RES_BIAS) {
            reconfig_data_format_srca(CB_S32);
            copy_init(CB_S32);
            for (uint32_t i = 0; i < nt; ++i) {
                copy_tile(CB_S32, i, i);
            }
        }
        if (use_lofi) {
            mm_k<SIG_FID>(icb, wcb, ct, rp, kt, pc, nq, s == 0);
        } else {
            mm_k<MM_FID>(icb, wcb, ct, rp, kt, pc, nq, s == 0);
        }
        if (o.epi == E_RES_BIAS) {
            add_acc_init(CB_S16, CB_CONST);
            for (uint32_t r = 0; r < rp; ++r) {
                for (uint32_t t = 0; t < ct; ++t) {
                    add_acc(CB_S16, CB_CONST, t, CST_ZERO, ct * r + t);
                }
            }
        } else if (o.epi == E_BIAS_GELU) {
            fast_gelu_init();
            for (uint32_t i = 0; i < nt; ++i) {
                fast_gelu(i);
            }
        }
        tile_regs_commit();
        if (n16) cb_pop_front(CB_S16, n16);
        if (n32) cb_pop_front(CB_S32, n32);
        cb_reserve_back(ocb, nt);
        tile_regs_wait();
        pack_reconfig_data_format(ocb);
        for (uint32_t i = 0; i < nt; ++i) {
            pack_tile<true>(i, ocb, i);
        }
        tile_regs_release();
        cb_push_back(ocb, nt);
    }
    cb_pop_front(icb, rp * kt);
}

DM_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, ct = o.ct, nt = ct * rp;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t mul = (o.what == W_SFC2 && rp == 8) ? 1u : 2u;
    cb_point(icb, o.a[OA_IN0], (o.kt / o.piece) * rp * o.piece, o.in0_8 ? T8 : T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * ct * o.piece, o.wbf16 ? T16 : T8);
    if (o.epi != E_NONE) {
        cb_point(CB_S16, o.a[OA_S16], (o.epi == E_POS) ? (2 * nt) : 4u, T16);
    }
    if (o.epi == E_RES_BIAS) {
        cb_point(CB_S32, o.a[OA_S32], mul * nt, T16);
    }
    if (o.out_8) {
        cb_point(CB_O8, o.a[OA_O8], 2 * nt, T8);
    } else {
        cb_point(CB_O16, o.a[OA_O16], mul * nt, T16);
    }
    mm_r(o);
}

DM_HOT void norm_row(bool is_post, uint32_t ocb) {
    cb_wait_front(CB_IN0, S_NORM_K);
    tile_regs_acquire();
    mul_acc_init(CB_IN0, CB_IN0);
    for (uint32_t k = 0; k < S_NORM_K; ++k) {
        mul_acc(CB_IN0, CB_IN0, k, k, 0);
    }
    mm_init_f<MathFidelity::HiFi3>(CB_IN0, CB_CONST);
    for (uint32_t k = 0; k < S_NORM_K; ++k) {
        mm_f<MathFidelity::HiFi3>(CB_IN0, CB_CONST, k, CST_ONES, 1);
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
    if (is_post) {
        cb_wait_front(CB_S16, 2 * S_NORM_K);
    }
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi3>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_S; ++g) {
        mm_f<MathFidelity::HiFi3>(CB_R, CB_CONST, 2 * g, CST_ONES, 0);
        mm_f<MathFidelity::HiFi3>(CB_R, CB_CONST, 2 * g + 1, CST_ONES, 1);
    }
    fscale(0, INV_SD);
    fscale(1, INV_SD32);
    mul_binary_tile_init();
    mul_binary_tile(1, 1, 2);
    sub_binary_tile_init();
    sub_binary_tile(0, 2, 0);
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

    for (uint32_t k0 = 0; k0 < S_NORM_K; k0 += 4) {
        tile_regs_acquire();
        fpu_sub_init(CB_IN0, CB_SCR);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_sub(CB_IN0, CB_SCR, k0 + j, 1, j);
        }
        load(CB_SCR, 0, 6);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 6, j);
        }
        if (is_post) {
            for (uint32_t j = 0; j < 4; ++j) {
                load(CB_S16, k0 + j, 5);
                mul_binary_tile_init();
                mul_binary_tile(j, 5, j);
                load(CB_S16, S_NORM_K + k0 + j, 7);
                add_binary_tile_init();
                add_binary_tile(j, 7, j);
            }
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
    cb_pop_front(CB_IN0, S_NORM_K);
    if (is_post) {
        cb_pop_front(CB_S16, 2 * S_NORM_K);
    }
}

DM_OS void run_norm(const TOp& o) {
    const bool is_post = (o.what == W_POSTLN);
    const uint32_t ocb = o.out_8 ? CB_O8 : CB_O16;
    cb_point(CB_IN0, o.a[OA_X32], 2 * S_NORM_K, T16);
    cb_point(ocb, o.a[o.out_8 ? OA_O8 : OA_O16], S_NORM_K, o.out_8 ? T8 : T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2 * 2 * NCG_S, T32);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);
    if (is_post) {
        cb_point(CB_S16, o.a[OA_S16], 2 * 2 * S_NORM_K, T16);
    }
    for (uint32_t it = 0; it < o.nitems; ++it) {
        norm_row(is_post, ocb);
    }
}

DM_HOT void run_rms(const TOp& o) {
    cb_point(CB_X32, o.a[OA_X32], S_NORM_K, T32);
    cb_point(CB_O16, o.a[OA_O16], S_NORM_K, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG_S, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);

    cb_wait_front(CB_X32, S_NORM_K);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < S_NORM_K; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);

    cb_wait_front(CB_R, NCG_S);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi3>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_S; ++g) {
        mm_f<MathFidelity::HiFi3>(CB_R, CB_CONST, g, CST_ONES, 0);
    }
    fscale(0, INV_SD);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_S);
    fast_rsqrt_init();
    fast_rsqrt(0);
    tile_regs_commit();
    cb_pop_front(CB_R, NCG_S);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    for (uint32_t k0 = 0; k0 < S_NORM_K; k0 += 4) {
        tile_regs_acquire();
        fpu_mul_init(CB_X32, CB_SCR);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_mul(CB_X32, CB_SCR, k0 + j, 0, j);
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
    cb_pop_front(CB_X32, S_NORM_K);
}

// 1-pass non-chunked 4-row-batched ROW_MOP Attention (all S_M=32 K/V tiles already resident in L1!):
//   - Zero online rescaling / zero merge_2_rows / separate CB_SS & CB_D (TRISC2->TRISC0, zero stall!)
//   - Only 3 batch iterations for 12 rows (bn = 4, 4, 4) or 10 rows (bn = 4, 4, 2)
DM_HOT void attn_batch_1pass(uint32_t rb, uint32_t bn) {
    constexpr uint32_t KV_V = S_M * S_HD;
    const uint32_t n_s = bn * S_M;

    // 1. S[bn, 32] = Q[bn, 3] @ K^T[3, 32]
    cb_reserve_back(CB_SS, n_s);
    reconfig_data_format(CB_KV, CB_Q);
    pack_reconfig_data_format(CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, 4, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, 4, 2, S_HD)));
    for (uint32_t r2 = 0; r2 < bn; r2 += 2) {
        const uint32_t q_off = (rb + r2) * S_HD;
        for (uint32_t j = 0; j < S_M; j += 4) {
            tile_regs_acquire();
            UNPACK(({
                for (uint32_t d = 0; d < S_HD; ++d) {
                    llk_unpack_AB_matmul(CB_Q, CB_KV, q_off + d, d * S_M + j, 4, 2, S_HD);
                }
            }));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 4, 2, S_HD)));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t rr = 0; rr < 2; ++rr) {
                for (uint32_t q = 0; q < 4; ++q) {
                    pack_tile<true>(4 * rr + q, CB_SS, (r2 + rr) * S_M + j + q);
                }
            }
            tile_regs_release();
        }
    }
    cb_push_back(CB_SS, n_s);
    cb_wait_front(CB_SS, n_s);

    // 2. m[bn] = row_max(S[bn, 32]) in ONE single acquire!
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, bn);
    tile_regs_acquire();
    for (uint32_t r = 0; r < bn; ++r) {
        for (uint32_t i = 0; i < S_M; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, r * S_M + i, CST_ONES, r);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_M);
    for (uint32_t r = 0; r < bn; ++r) {
        pack_tile<true>(r, CB_M, r);
    }
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, bn);
    cb_wait_front(CB_M, bn);

    // 3. P[bn, 32] = exp(S - m) streaming CB_SS -> CB_D (TRISC2->TRISC0, ZERO stall!)
    cb_reserve_back(CB_D, n_s);
    reconfig_data_format(CB_SS, CB_M);
    pack_reconfig_data_format(CB_D);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    for (uint32_t r = 0; r < bn; ++r) {
        for (uint32_t j = 0; j < S_M; j += 8) {
            const uint32_t base = r * S_M + j;
            tile_regs_acquire();
            sub_tiles_bcast_cols(CB_SS, CB_M, base, r, 0);
            for (uint32_t i = 0; i < 7; ++i) {
                sub_tiles_bcast_cols(CB_SS, CB_M, base + i + 1, r, i + 1);
                exp_tile<true>(i);
            }
            exp_tile<true>(7);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 8; ++i) {
                pack_tile<true>(i, CB_D, base + i);
            }
            tile_regs_release();
        }
    }
    cb_push_back(CB_D, n_s);
    cb_pop_front(CB_SS, n_s);
    cb_pop_front(CB_M, bn);
    cb_wait_front(CB_D, n_s);

    // 4a. O[bn, 3] = P[bn, 32] @ V[32, 3] (1 init, k_steps=32 ROW_MOP!)
    cb_reserve_back(CB_OP, bn * S_HD);
    reconfig_data_format(CB_KV, CB_D);
    pack_reconfig_data_format(CB_OP);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_D, CB_KV, 0, S_HD, 2)));
    UNPACK((llk_unpack_AB_matmul_init(CB_D, CB_KV, 0, S_HD, 2, S_M)));
    for (uint32_t r2 = 0; r2 < bn; r2 += 2) {
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t i = 0; i < S_M; ++i) {
                llk_unpack_AB_matmul(CB_D, CB_KV, r2 * S_M + i, KV_V + i * S_HD, S_HD, 2, S_M);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, S_HD, 2, S_M)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 6; ++i) {
            pack_tile<true>(i, CB_OP, r2 * S_HD + i);
        }
        tile_regs_release();
    }
    cb_push_back(CB_OP, bn * S_HD);

    // 4b. inv_l[bn] = recip(P[bn, 32] @ ONES[32, 1]) in ONE single acquire -> reuse CB_M!
    cb_reserve_back(CB_M, bn);
    reconfig_data_format(CB_CONST, CB_D);
    pack_reconfig_data_format(CB_M);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_D, CB_CONST, 0, 1, bn)));
    UNPACK((llk_unpack_AB_matmul_init(CB_D, CB_CONST, 0, 1, bn, S_M)));
    tile_regs_acquire();
    UNPACK(({
        for (uint32_t i = 0; i < S_M; ++i) {
            llk_unpack_AB_matmul(CB_D, CB_CONST, i, CST_ONES, 1, bn, S_M);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, bn, S_M)));
    fast_recip_init();
    for (uint32_t r = 0; r < bn; ++r) {
        fast_recip(r, VectorMode::C);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < bn; ++r) {
        pack_tile<true>(r, CB_M, r);
    }
    tile_regs_release();
    cb_push_back(CB_M, bn);
    cb_pop_front(CB_D, n_s);

    // 5. OUT[bn, 3] = O * inv_l -> CB_O8 (2 rows at a time, overlapped with BRISC writes!)
    cb_wait_front(CB_OP, bn * S_HD);
    cb_wait_front(CB_M, bn);
    pack_reconfig_data_format(CB_O8);
    mul_bcast_cols_acc2_init(CB_OP, CB_M);
    for (uint32_t r2 = 0; r2 < bn; r2 += 2) {
        cb_reserve_back(CB_O8, 2 * S_HD);
        tile_regs_acquire();
        for (uint32_t rr = 0; rr < 2; ++rr) {
            for (uint32_t d = 0; d < S_HD; ++d) {
                mul_bcast_cols_acc2(CB_OP, CB_M, (r2 + rr) * S_HD + d, r2 + rr, rr * S_HD + d);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 6; ++i) {
            pack_tile<true>(i, CB_O8, i);
        }
        tile_regs_release();
        cb_push_back(CB_O8, 2 * S_HD);
    }
    cb_pop_front(CB_OP, bn * S_HD);
    cb_pop_front(CB_M, bn);
}

DM_OS void run_attn(const TOp& o) {
    const uint32_t nr = o.nitems;  // 12 or 10
    cb_point(CB_Q, o.a[OA_Q], 12 * S_HD, T8);
    cb_point(CB_KV, o.a[OA_KV], 2 * S_M * S_HD, T8);
    cb_point(CB_SS, o.a[OA_SS], 4 * S_M, T16);
    cb_point(CB_D, o.a[OA_D], 4 * S_M, T16);
    cb_point(CB_M, o.a[OA_M], 4, T16);
    cb_point(CB_OP, o.a[OA_OP], 4 * S_HD, T16);
    cb_point(CB_O8, o.a[OA_O8], 4 * S_HD, T8);
    cb_wait_front(CB_Q, nr * S_HD);
    cb_wait_front(CB_KV, 2 * S_M * S_HD);
    for (uint32_t rb = 0; rb < nr; rb += 4) {
        const uint32_t bn = (nr - rb < 4) ? (nr - rb) : 4u;
        attn_batch_1pass(rb, bn);
    }
    cb_pop_front(CB_Q, nr * S_HD);
    cb_pop_front(CB_KV, 2 * S_M * S_HD);
}

DM_OS void run_pool(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], 4, T16);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);
    for (uint32_t it = 0; it < o.nitems; ++it) {
        cb_wait_front(CB_IN0, 4);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_IN0);
        mm_f<MathFidelity::HiFi2>(CB_CONST, CB_IN0, CST_PTOP, 0, 0);
        mm_f<MathFidelity::HiFi2>(CB_CONST, CB_IN0, CST_PTOP, 1, 0);
        mm_f<MathFidelity::HiFi2>(CB_CONST, CB_IN0, CST_PBOT, 2, 0);
        mm_f<MathFidelity::HiFi2>(CB_CONST, CB_IN0, CST_PBOT, 3, 0);
        tile_regs_commit();
        cb_pop_front(CB_IN0, 4);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
    }
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N_VIS);
    TOp o;
    for (uint32_t op = 0; op < N_OPS_CAM; ++op) {
        read_opd(o);
        switch (o.kind) {
            case K_MM: run_mm(o); break;
            case K_NORM: run_norm(o); break;
            case K_RMS: run_rms(o); break;
            case K_ATTN: run_attn(o); break;
            case K_POOL: run_pool(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_CONST, CST_N_VIS);
}
