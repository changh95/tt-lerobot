// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (MOLMO_VISION) TRISC — 2-Camera Batched Roofline Overhaul:
//   - 100% MM_R ROW_MOP=true + k_steps matmuls (LoFi MLP, fast_gelu, fast_silu, 1-phase LoFi ELWADD bias!)
//   - 1-round 96-core NCG_S=2 LayerNorm (3x6-tile apply + fast_rsqrt -> bfp8)
//   - 96-core (16x6) 2-Row Blocked ROW_MOP bfp8 SigLIP FlashAttention (fused P@V [6 regs] + P@ONES [2 regs]!)
//   - Exact fp32 4-key Pool2D Attention with fast_exp + fast_recip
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
#include "mv_defs.hpp"

using namespace molmo;
using namespace mv;

namespace {

constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
constexpr uint32_t BAT_CAMS = (NUM_CAMS == 2) ? 2u : 1u;
constexpr uint32_t N_GROUPS = NUM_CAMS / BAT_CAMS;
constexpr uint32_t EPS_S = get_compile_time_arg_val(CT_EPS_S);
constexpr uint32_t INV_SD = get_compile_time_arg_val(CT_INV_SD);
constexpr uint32_t INV_SD32 = get_compile_time_arg_val(CT_INV_SD32);

#ifdef MOLMO_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(MOLMO_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity MLP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#ifdef MOLMO_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(MOLMO_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity SATT_FID = ATT_FID;
constexpr MathFidelity SPV_FID = (ATT_FID == MathFidelity::HiFi2 || ATT_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : ATT_FID;

// ------------------------------------------------------------------ Fast SFPU wrappers
ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::mo_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mo_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::mo_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mo_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::mo_exp21_fast_init)); }
ALWI void fast_exp(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mo_exp21_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::mo_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mo_recip_fast, (DST_ACCUM_MODE), idst, vm));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::mo_rsqrt_fast_init)); }
ALWI void fast_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mo_rsqrt_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

MO_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
MO_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
MO_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
MO_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
MO_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
MO_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
MO_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// ROW_MOP=true + k_steps=pc block matmul (ct * rp <= 8, nsub == 1 always!)
template <MathFidelity FID>
MO_NOINL void mm_k(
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
    uint32_t kind, what, rpb, kt, piece, np, ct, epi, wbf16, in0_8, out_8, w_slots, nitems;
    uint32_t a[OA_N];
};

MO_OS void read_opd(TOp& o) {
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

MO_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, ct = o.ct, kt = o.kt, pc = o.piece, nq = kt / pc, nt = ct * rp;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const bool is8 = (o.out_8 != 0);
    const uint32_t ocb = is8 ? CB_O8 : CB_O16;
    const bool has_s16 = (o.epi != E_NONE && o.epi != E_SWIGLU);
    const uint32_t n16 = (o.epi == E_POS) ? nt : (has_s16 ? ct : 0u);
    const uint32_t nres = (o.epi == E_RES_BIAS) ? nt : 0u;
    const uint32_t nout = (o.epi == E_SWIGLU) ? rp : nt;
    const bool use_lofi = (o.what == W_SQKV || o.what == W_SO || o.what == W_SFC1 || o.what == W_SFC2);

    cb_point(icb, o.a[OA_IN0], rp * kt, o.in0_8 ? T8 : T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * ct * pc, o.wbf16 ? T16 : T8);
    if (has_s16) {
        cb_point(CB_S16, o.a[OA_S16], (o.epi == E_POS) ? (2 * nt) : (4 * ct), T16);
    }
    if (nres) {
        cb_point(CB_RES16, o.a[OA_S32], 2 * nt, T16);
    }
    cb_point(ocb, o.a[OA_O16], 2 * nt, is8 ? T8 : T16);

    for (uint32_t s = 0; s < o.np; ++s) {
        if (n16) cb_wait_front(CB_S16, n16);
        if (nres) cb_wait_front(CB_RES16, nres);
        tile_regs_acquire();
        if (o.epi == E_POS) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t i = 0; i < nt; ++i) copy_tile(CB_S16, i, i);
        } else if (o.epi == E_BIAS || o.epi == E_BIAS_GELU) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                for (uint32_t t = 0; t < ct; ++t) copy_tile(CB_S16, t, ct * r + t);
            }
        } else if (o.epi == E_RES_BIAS) {
            reconfig_data_format_srca(CB_RES16);
            copy_init(CB_RES16);
            for (uint32_t i = 0; i < nt; ++i) copy_tile(CB_RES16, i, i);
        }

        if (use_lofi) {
            mm_k<MLP_FID>(icb, wcb, ct, rp, kt, pc, nq, s == 0);
        } else {
            mm_k<MM_FID>(icb, wcb, ct, rp, kt, pc, nq, s == 0);
        }

        if (o.epi == E_RES_BIAS) {
            add_acc_init(CB_S16, CB_CONST);
            for (uint32_t r = 0; r < rp; ++r) {
                for (uint32_t t = 0; t < ct; ++t) add_acc(CB_S16, CB_CONST, t, CST_ZERO, ct * r + t);
            }
        } else if (o.epi == E_BIAS_GELU) {
            fast_gelu_init();
            for (uint32_t i = 0; i < nt; ++i) fast_gelu(i);
        } else if (o.epi == E_SWIGLU) {
            fast_silu_init();
            for (uint32_t r = 0; r < rp; ++r) fast_silu(2 * r + 1);
            mul_binary_tile_init();
            for (uint32_t r = 0; r < rp; ++r) mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
        }
        tile_regs_commit();
        if (n16) cb_pop_front(CB_S16, n16);
        if (nres) cb_pop_front(CB_RES16, nres);

        cb_reserve_back(ocb, nout);
        tile_regs_wait();
        pack_reconfig_data_format(ocb);
        if (o.epi == E_SWIGLU) {
            for (uint32_t r = 0; r < rp; ++r) pack_tile<true>(2 * r, ocb, r);
        } else {
            for (uint32_t i = 0; i < nout; ++i) pack_tile<true>(i, ocb, i);
        }
        tile_regs_release();
        cb_push_back(ocb, nout);
    }
    cb_pop_front(icb, rp * kt);
}

// 96-core 1-round NCG_S=2 LayerNorm (18 bf16 tiles/core = 3x6-tile apply + fast_rsqrt -> bfp8 CB_O8!)
MO_HOT void run_norm(const TOp& o) {
    cb_point(CB_X16, o.a[OA_X32], S_NORM_K, T16);
    cb_point(CB_O8, o.a[OA_O16], S_NORM_K, T8);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2 * NCG_S, T32);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);

    cb_wait_front(CB_X16, S_NORM_K);
    tile_regs_acquire();
    mul_acc_init(CB_X16, CB_X16);
    for (uint32_t k = 0; k < S_NORM_K; ++k) mul_acc(CB_X16, CB_X16, k, k, 0);
    mm_init_f<MathFidelity::HiFi2>(CB_X16, CB_CONST);
    for (uint32_t k = 0; k < S_NORM_K; ++k) mm_f<MathFidelity::HiFi2>(CB_X16, CB_CONST, k, CST_ONES, 1);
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
    fscale(0, INV_SD);
    fscale(1, INV_SD32);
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

    for (uint32_t k0 = 0; k0 < S_NORM_K; k0 += 6) {
        tile_regs_acquire();
        fpu_sub_init(CB_X16, CB_SCR);
        for (uint32_t j = 0; j < 6; ++j) fpu_sub(CB_X16, CB_SCR, k0 + j, 1, j);
        load(CB_SCR, 0, 6);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 6; ++j) mul_binary_tile(j, 6, j);
        tile_regs_commit();
        cb_reserve_back(CB_O8, 6);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t j = 0; j < 6; ++j) pack_tile<true>(j, CB_O8, j);
        tile_regs_release();
        cb_push_back(CB_O8, 6);
    }
    cb_pop_front(CB_SCR, 2);
    cb_pop_front(CB_X16, S_NORM_K);
}

// 4-Row Blocked ROW_MOP SigLIP FlashAttention chunk (t0=0,n=8; t0=8,n=8; t0=16,n=7 with CST_VMASK22!)
//   - Q@K^T: rt=4, ct=2 ROW_MOP (2x fewer K unpacks, 1 init per chunk!)
//   - reduce_max: ALL 4 rows in ONE acquire!
//   - sub+exp: 1 init for all 4 rows, hardware SFPLOADMACRO exp_tile<true>!
//   - P@V + P@ONES: 2 halves x (6 DST P@V [LoFi] + 2 DST P@ONES [LoFi])!
MO_HOT void flash_chunk_4rows(uint32_t t0, uint32_t n, uint32_t c_idx, uint32_t ss_addr) {
    constexpr uint32_t KV_V = S_M * S_HD;
    cb_point(CB_SS, ss_addr, 4 * n, T16);
    cb_reserve_back(CB_SS, 4 * n);

    pack_reconfig_data_format(CB_SS);
    for (uint32_t j0 = 0; j0 < n; j0 += 2) {
        const uint32_t nc = (n - j0 < 2) ? (n - j0) : 2u;
        tile_regs_acquire();
        if (j0 == 0 || nc != 2) {
            reconfig_data_format(CB_KV8, CB_Q8);
            MATH((llk_math_matmul_init<SATT_FID, MM_THROTTLE, true>(CB_Q8, CB_KV8, 1, nc, 4)));
            UNPACK((llk_unpack_AB_matmul_init(CB_Q8, CB_KV8, 1, nc, 4, S_HD)));
        }
        UNPACK(({
            for (uint32_t d = 0; d < S_HD; ++d) {
                llk_unpack_AB_matmul(CB_Q8, CB_KV8, d, d * S_M + t0 + j0, nc, 4, S_HD);
            }
        }));
        MATH((llk_math_matmul<SATT_FID, MM_THROTTLE, true>(0, nc, 4, S_HD)));
        if (t0 + j0 + nc == S_M_VALID) {
            add_acc_init(CB_CONST, CB_CONST);
            for (uint32_t rr = 0; rr < 4; ++rr) {
                add_acc(CB_CONST, CB_CONST, CST_VMASK22, CST_ZERO, rr * nc + (nc - 1));
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t rr = 0; rr < 4; ++rr) {
            for (uint32_t jj = 0; jj < nc; ++jj) {
                pack_tile<true>(rr * nc + jj, CB_SS, rr * n + j0 + jj);
            }
        }
        tile_regs_release();
    }
    cb_push_back(CB_SS, 4 * n);
    cb_wait_front(CB_SS, 4 * n);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 4);
    tile_regs_acquire();
    for (uint32_t rr = 0; rr < 4; ++rr) {
        for (uint32_t i = 0; i < n; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, rr * n + i, CST_ONES, rr);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_M);
    for (uint32_t rr = 0; rr < 4; ++rr) pack_tile<true>(rr, CB_M, rr);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 4);
    cb_wait_front(CB_M, (c_idx + 1) * 4);

    reconfig_data_format(CB_SS, CB_M);
    pack_reconfig_data_format(CB_SS);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    for (uint32_t rr = 0; rr < 4; ++rr) {
        const uint32_t m_idx = c_idx * 4 + rr;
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
    cb_wait_front(CB_SS, 4 * n);

    // FUSE O = P[2, n] @ V[n, 3] (DST 0..5, LoFi) AND l = P[2, n] @ ONES (DST 6..7, LoFi) for 2 halves!
    cb_reserve_back(CB_OP, 4 * S_HD);
    cb_reserve_back(CB_PL, 4);
    for (uint32_t hb = 0; hb < 2; ++hb) {
        const uint32_t p_off = hb * 2 * n;
        tile_regs_acquire();
        reconfig_data_format(CB_KV8, CB_SS);
        MATH((llk_math_matmul_init<SPV_FID, MM_THROTTLE, true>(CB_SS, CB_KV8, 0, S_HD, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV8, 0, S_HD, 2, n)));
        UNPACK(({
            for (uint32_t i = 0; i < n; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_KV8, p_off + i, KV_V + (t0 + i) * S_HD, S_HD, 2, n);
            }
        }));
        MATH((llk_math_matmul<SPV_FID, MM_THROTTLE, true>(0, S_HD, 2, n)));
        reconfig_data_format(CB_CONST, CB_SS);
        MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 2, n)));
        UNPACK(({
            for (uint32_t i = 0; i < n; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_CONST, p_off + i, CST_ONES, 1, 2, n);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(2 * S_HD, 1, 2, n)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OP);
        for (uint32_t i = 0; i < 2 * S_HD; ++i) pack_tile<true>(i, CB_OP, hb * 2 * S_HD + i);
        pack_reconfig_data_format(CB_PL);
        pack_tile<true>(2 * S_HD + 0, CB_PL, hb * 2 + 0);
        pack_tile<true>(2 * S_HD + 1, CB_PL, hb * 2 + 1);
        tile_regs_release();
    }
    cb_pop_front(CB_SS, 4 * n);
    cb_push_back(CB_OP, 4 * S_HD);
    cb_push_back(CB_PL, 4);
}

MO_HOT void merge_3_4rows() {
    constexpr uint32_t NP = 3;
    cb_wait_front(CB_M, NP * 4);
    cb_wait_front(CB_OP, NP * 4 * S_HD);
    cb_wait_front(CB_PL, NP * 4);

    cb_reserve_back(CB_D, 4 * NP);
    for (uint32_t rr = 0; rr < 4; ++rr) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_M);
        copy_init(CB_M);
        copy_tile(CB_M, rr, 0);
        for (uint32_t c = 0; c < NP; ++c) copy_tile(CB_M, c * 4 + rr, 1 + c);
        binary_max_tile_init();
        binary_max_tile(0, 2, 0, VectorMode::C);
        binary_max_tile(0, 3, 0, VectorMode::C);
        sub_binary_tile_init();
        for (uint32_t c = 0; c < NP; ++c) sub_binary_tile(1 + c, 0, 1 + c, VectorMode::C);
        exp_tile_init<true>();
        for (uint32_t c = 0; c < NP; ++c) exp_tile<true>(1 + c, VectorMode::C);
        reconfig_data_format_srca(CB_PL);
        copy_init(CB_PL);
        for (uint32_t c = 0; c < NP; ++c) copy_tile(CB_PL, c * 4 + rr, 4 + c);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < NP; ++c) mul_binary_tile(4 + c, 1 + c, 4 + c, VectorMode::C);
        add_binary_tile_init();
        add_binary_tile(4, 5, 4, VectorMode::C);
        add_binary_tile(4, 6, 4, VectorMode::C);
        fast_recip_init();
        fast_recip(4, VectorMode::C);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < NP; ++c) mul_binary_tile(1 + c, 4, 1 + c, VectorMode::C);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_D);
        for (uint32_t c = 0; c < NP; ++c) pack_tile<true>(1 + c, CB_D, rr * NP + c);
        tile_regs_release();
    }
    cb_push_back(CB_D, 4 * NP);
    cb_wait_front(CB_D, 4 * NP);

    for (uint32_t hb = 0; hb < 2; ++hb) {
        cb_reserve_back(CB_O8, 2 * S_HD);
        tile_regs_acquire();
        mul_bcast_cols_acc2_init(CB_OP, CB_D);
        for (uint32_t rr = 0; rr < 2; ++rr) {
            const uint32_t r4 = hb * 2 + rr;
            for (uint32_t c = 0; c < NP; ++c) {
                for (uint32_t d = 0; d < S_HD; ++d) {
                    mul_bcast_cols_acc2(CB_OP, CB_D, (c * 4 + r4) * S_HD + d, r4 * NP + c, rr * S_HD + d);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t i = 0; i < 2 * S_HD; ++i) pack_tile<true>(i, CB_O8, i);
        tile_regs_release();
        cb_push_back(CB_O8, 2 * S_HD);
    }

    cb_pop_front(CB_D, 4 * NP);
    cb_pop_front(CB_M, NP * 4);
    cb_pop_front(CB_OP, NP * 4 * S_HD);
    cb_pop_front(CB_PL, NP * 4);
}

MO_OS void run_attn(const TOp& o) {
    cb_point(CB_Q8, o.a[OA_Q], BAT_CAMS * S_ATT_QR * S_HD, T8);
    cb_point(CB_KV8, o.a[OA_KV], BAT_CAMS * 2 * S_M * S_HD, T8);
    cb_point(CB_M, o.a[OA_M], 3 * 4, T16);
    cb_point(CB_OP, o.a[OA_OP], 3 * 4 * S_HD, T16);
    cb_point(CB_PL, o.a[OA_PL], 3 * 4, T32);
    cb_point(CB_D, o.a[OA_D], 4 * 3, T16);
    cb_point(CB_O8, o.a[OA_O16], 2 * 2 * S_HD, T8);

    for (uint32_t bc = 0; bc < o.nitems; ++bc) {
        cb_wait_front(CB_Q8, S_ATT_QR * S_HD);
        cb_wait_front(CB_KV8, 2 * S_M * S_HD);
        flash_chunk_4rows(0, 8, 0, o.a[OA_SS]);
        flash_chunk_4rows(8, 8, 1, o.a[OA_SS]);
        flash_chunk_4rows(16, 7, 2, o.a[OA_SS]);
        merge_3_4rows();
        cb_pop_front(CB_Q8, S_ATT_QR * S_HD);
        cb_pop_front(CB_KV8, 2 * S_M * S_HD);
    }
}

MO_OS void run_pool_repack(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], P_POOL_MT, T16);
    cb_point(CB_S16, o.a[OA_S16], P_M, T16);
    cb_point(CB_O16, o.a[OA_O16], P_M, T16);
    for (uint32_t bc = 0; bc < o.nitems; ++bc) {
        cb_wait_front(CB_IN0, P_POOL_MT);
        cb_wait_front(CB_S16, P_M);
        cb_reserve_back(CB_O16, P_M);
        tile_regs_acquire();
        for (uint32_t r = 0; r < P_M; ++r) {
            load(CB_IN0, r, r);
            for (uint32_t j = 1; j < P_SLOTS; ++j) {
                load(CB_IN0, j * P_M + r, 7);
                fadd(r, 7, r);
            }
            load(CB_S16, r, 7);
            fmul(r, 7, r);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t r = 0; r < P_M; ++r) pack_tile<true>(r, CB_O16, r);
        tile_regs_release();
        cb_push_back(CB_O16, P_M);
        cb_pop_front(CB_IN0, P_POOL_MT);
        cb_pop_front(CB_S16, P_M);
    }
}

MO_HOT void run_pattn(const TOp& o) {
    cb_point(CB_Q, o.a[OA_Q], S_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * P_SLOTS * S_HD, T16);
    cb_point(CB_S16, o.a[OA_S16], P_SLOTS, T16);
    cb_point(CB_SCR, o.a[OA_SCR], P_SLOTS, T32);
    cb_point(CB_D32, o.a[OA_D], P_SLOTS, T32);
    cb_point(CB_O16, o.a[OA_O16], S_HD, T16);

    for (uint32_t it = 0; it < o.nitems; ++it) {
        cb_wait_front(CB_Q, S_HD);
        cb_wait_front(CB_KV, 2 * P_SLOTS * S_HD);
        cb_wait_front(CB_S16, P_SLOTS);

        cb_reserve_back(CB_SCR, P_SLOTS);
        tile_regs_acquire();
        mul_acc_init(CB_Q, CB_KV);
        for (uint32_t j = 0; j < P_SLOTS; ++j) {
            for (uint32_t d = 0; d < S_HD; ++d) mul_acc(CB_Q, CB_KV, d, j * S_HD + d, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SCR);
        for (uint32_t j = 0; j < P_SLOTS; ++j) pack_tile<true>(j, CB_SCR, j);
        tile_regs_release();
        cb_push_back(CB_SCR, P_SLOTS);
        cb_wait_front(CB_SCR, P_SLOTS);

        cb_reserve_back(CB_D32, P_SLOTS);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi3>(CB_SCR, CB_CONST);
        for (uint32_t j = 0; j < P_SLOTS; ++j) mm_f<MathFidelity::HiFi3>(CB_SCR, CB_CONST, j, CST_ONES, j);
        for (uint32_t j = 0; j < P_SLOTS; ++j) {
            load(CB_S16, j, 5);
            fadd(j, 5, j);
        }
        fmax(0, 1, 4);
        fmax(4, 2, 4);
        fmax(4, 3, 4);
        sub_binary_tile_init();
        for (uint32_t j = 0; j < P_SLOTS; ++j) sub_binary_tile(j, 4, j);
        fast_exp_init();
        for (uint32_t j = 0; j < P_SLOTS; ++j) fast_exp(j);
        add_binary_tile_init();
        add_binary_tile(0, 1, 4);
        add_binary_tile(4, 2, 4);
        add_binary_tile(4, 3, 4);
        fast_recip_init();
        fast_recip(4);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < P_SLOTS; ++j) mul_binary_tile(j, 4, j);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_D32);
        for (uint32_t j = 0; j < P_SLOTS; ++j) pack_tile<true>(j, CB_D32, j);
        tile_regs_release();
        cb_push_back(CB_D32, P_SLOTS);
        cb_pop_front(CB_SCR, P_SLOTS);
        cb_wait_front(CB_D32, P_SLOTS);

        cb_reserve_back(CB_O16, S_HD);
        tile_regs_acquire();
        mul_acc_init(CB_D32, CB_KV);
        for (uint32_t d = 0; d < S_HD; ++d) {
            for (uint32_t j = 0; j < P_SLOTS; ++j) mul_acc(CB_D32, CB_KV, j, (P_SLOTS + j) * S_HD + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t d = 0; d < S_HD; ++d) pack_tile<true>(d, CB_O16, d);
        tile_regs_release();
        cb_push_back(CB_O16, S_HD);
        cb_pop_front(CB_D32, P_SLOTS);
        cb_pop_front(CB_Q, S_HD);
        cb_pop_front(CB_KV, 2 * P_SLOTS * S_HD);
        cb_pop_front(CB_S16, P_SLOTS);
    }
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN08, CB_W8, CB_O8);
    cb_wait_front(CB_CONST, CST_N_VIS);
    TOp o;
    for (uint32_t grp = 0; grp < N_GROUPS; ++grp) {
        for (uint32_t op = 0; op < N_OPS_CAM; ++op) {
            read_opd(o);
            switch (o.kind) {
                case K_MM: run_mm(o); break;
                case K_NORM: run_norm(o); break;
                case K_ATTN: run_attn(o); break;
                case K_POOL_REPACK: run_pool_repack(o); break;
                case K_PATTN: run_pattn(o); break;
                default: break;
            }
        }
    }
    cb_pop_front(CB_CONST, CST_N_VIS);
}
