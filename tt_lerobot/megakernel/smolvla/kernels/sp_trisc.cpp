// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (SMOL_PREFIX) TRISC:
//   - Language embed scaling (sqrt(960)) + State proj (bf16)
//   - 16L SmolVLM2 Llama (bfp8 weights, ct=1 balanced VO/VDOWN, fast interleaved Horner SiLU,
//     fast setexp-poly exp, fused single-acquire attention O=P@V + l=P@ONES + recip, fused Cross-KV)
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
#include "sp_defs.hpp"

using namespace smol;
using namespace sp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_V = get_compile_time_arg_val(CT_EPS_V);
constexpr uint32_t INV_VD = get_compile_time_arg_val(CT_INV_VD);
constexpr uint32_t EMB_SC = get_compile_time_arg_val(CT_EMB_SC);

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

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::smol_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, smol_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::smol_exp21_fast_init)); }
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, smol_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::smol_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, smol_recip_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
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

struct TOp {
    uint32_t kind, what, layer, rpb, kt, piece, np, p0, ct, wbf16, epi, w_slots, in0_8;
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

SMOL_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, ct = o.ct, kt = o.kt, pc = o.piece, nq = kt / pc;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    cb_point(icb, o.a[OA_IN0], nq * rp * pc, o.in0_8 ? T8 : T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * ct * pc, o.wbf16 ? T16 : T8);
    if (o.epi == E_ROPE) {
        cb_point(CB_S16, o.a[OA_S16], 8 * rp, T16);
    }
    if (o.epi == E_RES || o.epi == E_RES_LAST) {
        cb_point(CB_S32, o.a[OA_S32], 2 * ct * rp, T32);
    }
    if (o.what == W_VQKV) {
        cb_point(CB_O16, o.a[OA_O16], 2 * ct * rp, T16);
        if ((o.layer & 1u) == 0) {
            cb_point(CB_O8, o.a[OA_O8], 2 * ct * rp, T8);
        }
    } else if (o.what == W_CROSS_KV || o.what == W_VGU) {
        cb_point(CB_O8, o.a[OA_O8], 2 * ct * rp, T8);
    } else {
        cb_point(CB_O32, o.a[OA_O32], 2 * ct * rp, T32);
    }

    const uint32_t n32 = (o.epi == E_RES || o.epi == E_RES_LAST) ? (ct * rp) : 0;
    for (uint32_t s = 0; s < o.np; ++s) {
        const uint32_t p = o.p0 + s;
        const bool out8 =
            (o.what == W_CROSS_KV || o.what == W_VGU) || (o.what == W_VQKV && p >= V_HQ && ((o.layer & 1u) == 0));
        const bool is16 = (o.what == W_VQKV && !out8);
        const uint32_t ocb = out8 ? CB_O8 : (is16 ? CB_O16 : CB_O32);
        const uint32_t n16 = (o.epi == E_ROPE && p < 20) ? (4 * rp) : 0;
        if (n16) {
            cb_wait_front(CB_S16, n16);
        }
        if (n32) {
            cb_wait_front(CB_S32, n32);
        }
        tile_regs_acquire();
        if (n32) {
            reconfig_data_format_srca(CB_S32);
            copy_init(CB_S32);
            for (uint32_t i = 0; i < n32; ++i) {
                copy_tile(CB_S32, i, i);
            }
        }
        if (o.what == W_VGU || o.what == W_VDOWN) {
            mm_k<MLP_FID>(icb, wcb, ct, rp, kt, pc, nq, s == 0);
        } else {
            mm_k<MM_FID>(icb, wcb, ct, rp, kt, pc, nq, s == 0);
        }
        if (n16) {
            reconfig_data_format_srca(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t a = 2 * r, b = 2 * r + 1;
                copy_init(CB_S16);
                copy_tile(CB_S16, 4 * r + 0, 4);
                copy_tile(CB_S16, 4 * r + 1, 5);
                copy_tile(CB_S16, 4 * r + 2, 6);
                copy_tile(CB_S16, 4 * r + 3, 7);
                mul_binary_tile_init();
                mul_binary_tile(b, 5, 5);
                mul_binary_tile(b, 6, b);
                mul_binary_tile(a, 7, 7);
                mul_binary_tile(a, 4, a);
                add_binary_tile_init();
                add_binary_tile(a, 5, a);
                add_binary_tile(b, 7, b);
            }
        } else if (o.epi == E_SWIGLU) {
            fast_silu_init();
            for (uint32_t r = 0; r < rp; ++r) {
                fast_silu(2 * r + 1);
            }
            mul_binary_tile_init();
            for (uint32_t r = 0; r < rp; ++r) {
                mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
            }
        }
        tile_regs_commit();
        if (n16) {
            cb_pop_front(CB_S16, n16);
        }
        if (n32) {
            cb_pop_front(CB_S32, n32);
        }
        const uint32_t nout = (o.epi == E_SWIGLU) ? rp : (ct * rp);
        cb_reserve_back(ocb, nout);
        tile_regs_wait();
        pack_reconfig_data_format(ocb);
        if (o.epi == E_SWIGLU) {
            for (uint32_t r = 0; r < rp; ++r) {
                pack_tile<true>(2 * r, ocb, r);
            }
        } else {
            for (uint32_t i = 0; i < nout; ++i) {
                pack_tile<true>(i, ocb, i);
            }
        }
        tile_regs_release();
        cb_push_back(ocb, nout);
    }
    cb_pop_front(icb, rp * kt);
}

SMOL_HOT void run_norm(const TOp& o) {
    cb_point(CB_X32, o.a[OA_X32], 10, T32);
    cb_point(CB_O8, o.a[OA_O8], 10, T8);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG_V, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);

    cb_wait_front(CB_X32, 10);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < 10; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);

    cb_wait_front(CB_R, NCG_V);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi3>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_V; ++g) {
        mm_f<MathFidelity::HiFi3>(CB_R, CB_CONST, g, CST_ONES, 0);
    }
    fscale(0, INV_VD);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_V);
    fast_rsqrt_init();
    fast_rsqrt(0);
    tile_regs_commit();
    cb_pop_front(CB_R, NCG_V);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    for (uint32_t k0 = 0; k0 < 10; k0 += 5) {
        tile_regs_acquire();
        fpu_mul_init(CB_X32, CB_SCR);
        for (uint32_t j = 0; j < 5; ++j) {
            fpu_mul(CB_X32, CB_SCR, k0 + j, 0, j);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O8, 5);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t j = 0; j < 5; ++j) {
            pack_tile<true>(j, CB_O8, j);
        }
        tile_regs_release();
        cb_push_back(CB_O8, 5);
    }
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_X32, 10);
}

SMOL_HOT void flash_part(uint32_t kvcb, uint32_t q_off, uint32_t t0, uint32_t n, uint32_t ss_addr, bool single) {
    constexpr uint32_t KV_V = PT * V_HD;
    cb_point(CB_SS, ss_addr, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    // K stored in [d, t] layout -> ONE single ct=n, rt=1 ROW_MOP block Q@K^T (5x-8x fewer Q unpacks!)
    reconfig_data_format(kvcb, CB_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, kvcb, 1, n, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, kvcb, 1, n, 1, V_HD)));
    UNPACK(({
        for (uint32_t d = 0; d < V_HD; ++d) {
            llk_unpack_AB_matmul(CB_Q, kvcb, q_off + d, d * PT + t0, n, 1, V_HD);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, n, 1, V_HD)));
    add_acc_init(CB_MSK, CB_CONST);
    for (uint32_t i = 0; i < n; ++i) {
        add_acc(CB_MSK, CB_CONST, t0 + i, CST_ZERO, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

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
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);

    if (!single) {
        reconfig_data_format(CB_CONST, CB_M);
        mul_bcast_cols_init(CB_CONST, CB_M);
        cb_reserve_back(CB_PM, 1);
        tile_regs_acquire();
        mul_tiles_bcast_cols(CB_CONST, CB_M, CST_ONES, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_PM, 0);
        tile_regs_release();
        cb_push_back(CB_PM, 1);
    }

    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    tile_regs_acquire();
    sub_tiles_bcast_cols(CB_SS, CB_M, 0, 0, 0);
    for (uint32_t i = 0; i < n - 1; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i + 1, 0, i + 1);
        exp_tile<true>(i);
    }
    exp_tile<true>(n - 1);
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_reserve_back(CB_SS, n);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);
    cb_pop_front(CB_M, 1);

    // FUSE O = P @ V (DST 0, 1 via ct_dim=2) AND l = P @ ONES (DST 2, HiFi2 exact for bf16!) in ONE DST acquire!
    // When single (PT <= 8, covers ALL buckets l32/l64/l128!): recip(2) + fmul right here -> ZERO CB_PL roundtrip!
    const uint32_t ocb = single ? CB_O8 : CB_OP;
    cb_reserve_back(ocb, V_HD);
    if (!single) {
        cb_reserve_back(CB_PL, 1);
    }
    tile_regs_acquire();
    reconfig_data_format(kvcb, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, kvcb, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, kvcb, 0, 2, 1, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, kvcb, i, KV_V + (t0 + i) * V_HD, 2, 1, n);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, 1, n)));
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, n);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(2, 1, 1, n)));
    if (single) {
        fast_recip_init();
        fast_recip(2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(ocb);
    pack_tile<true>(0, ocb, 0);
    pack_tile<true>(1, ocb, 1);
    if (!single) {
        pack_to(2, CB_PL, 0);
    }
    tile_regs_release();
    cb_push_back(ocb, V_HD);
    if (!single) {
        cb_push_back(CB_PL, 1);
    }
    cb_pop_front(CB_SS, n);
}

SMOL_HOT void merge_parts(uint32_t np) {
    cb_wait_front(CB_OP, np * V_HD);
    cb_wait_front(CB_PM, np);
    cb_wait_front(CB_PL, np);
    cb_reserve_back(CB_D, np);
    tile_regs_acquire();
    load(CB_PM, 0, 0);
    for (uint32_t i = 1; i < np; ++i) {
        load(CB_PM, i, 1);
        fmax(0, 1, 0);
    }
    for (uint32_t i = 0; i < np; ++i) {
        load(CB_PM, i, 1 + i);
        fsub(1 + i, 0, 1 + i);
    }
    fast_exp_init();
    for (uint32_t i = 0; i < np; ++i) {
        fast_exp(1 + i);
    }
    load(CB_PL, 0, 0);
    fmul(0, 1, 0);
    for (uint32_t i = 1; i < np; ++i) {
        load(CB_PL, i, 7);
        fmul(7, 1 + i, 7);
        fadd(0, 7, 0);
    }
    frecip(0);
    for (uint32_t i = 0; i < np; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    load(CB_CONST, CST_IDENT, 0);
    for (uint32_t i = 0; i < np; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    for (uint32_t i = 0; i < np; ++i) {
        pack_tile<true>(1 + i, CB_D, i);
    }
    tile_regs_release();
    cb_push_back(CB_D, np);
    cb_wait_front(CB_D, np);

    cb_reserve_back(CB_O8, V_HD);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_D, CB_OP);
    for (uint32_t i = 0; i < np; ++i) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            mm_f<MathFidelity::HiFi4>(CB_D, CB_OP, i, i * V_HD + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_O8);
    for (uint32_t d = 0; d < V_HD; ++d) {
        pack_tile<true>(d, CB_O8, d);
    }
    tile_regs_release();
    cb_push_back(CB_O8, V_HD);
    cb_pop_front(CB_D, np);
    cb_pop_front(CB_OP, np * V_HD);
    cb_pop_front(CB_PM, np);
    cb_pop_front(CB_PL, np);
}

SMOL_OS void run_attn(const TOp& o) {
    constexpr uint32_t NP = ceil_div(PT, 6);
    const bool kv8 = ((o.layer & 1u) == 0);
    const uint32_t kvcb = kv8 ? CB_KV8 : CB_KV;
    cb_point(CB_Q, o.a[OA_Q], V_GQA * V_HD, T16);
    cb_point(kvcb, o.a[OA_KV], 2 * PT * V_HD, kv8 ? T8 : T16);
    cb_point(CB_MSK, o.a[OA_MSK], PT, T16);
    cb_point(CB_SS, o.a[OA_SS], 8, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 2, T32);
    cb_point(CB_OP, o.a[OA_OP], 2 * NP * V_HD, T16);
    cb_point(CB_PM, o.a[OA_PM], 2 * NP, T16);
    cb_point(CB_D, o.a[OA_D], NP, T32);
    cb_point(CB_O8, o.a[OA_O8], 2 * V_HD, T8);

    cb_wait_front(CB_Q, V_GQA * V_HD);
    cb_wait_front(kvcb, 2 * PT * V_HD);
    cb_wait_front(CB_MSK, PT);
    for (uint32_t hh = 0; hh < V_GQA; ++hh) {
        if constexpr (PT <= 8) {
            flash_part(kvcb, hh * V_HD, 0, PT, o.a[OA_SS], true);
        } else {
            for (uint32_t t0 = 0; t0 < PT; t0 += 6) {
                const uint32_t n = (PT - t0 < 6) ? (PT - t0) : 6;
                flash_part(kvcb, hh * V_HD, t0, n, o.a[OA_SS], false);
            }
            merge_parts(NP);
        }
    }
    cb_pop_front(CB_Q, V_GQA * V_HD);
    cb_pop_front(kvcb, 2 * PT * V_HD);
    cb_pop_front(CB_MSK, PT);
}

SMOL_OS void run_embed(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], 10, T16);
    cb_point(CB_O32, o.a[OA_O32], 10, T32);
    cb_wait_front(CB_S16, 10);
    for (uint32_t t0 = 0; t0 < 10; t0 += 5) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 5; ++j) {
            load(CB_S16, t0 + j, j);
            fscale(j, EMB_SC);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O32, 5);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t j = 0; j < 5; ++j) {
            pack_tile<true>(j, CB_O32, j);
        }
        tile_regs_release();
        cb_push_back(CB_O32, 5);
    }
    cb_pop_front(CB_S16, 10);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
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
    cb_pop_front(CB_CONST, CST_N);
}
