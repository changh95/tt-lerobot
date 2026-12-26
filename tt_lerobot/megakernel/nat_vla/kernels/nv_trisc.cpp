// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (NAT_VISION) TRISC:
//   - Batched 12L SigLIP2-768 (ROW_MOP=true + k_steps, bfp8 weights, fast Horner GELU-tanh)
//   - Single-pass 96-core exact FlashAttention (S_M = 8 tiles fit in DST 0..7!)
//   - Affine PostLN + Projector LayerNorm(3072, eps=1e-5) + 2-layer MLP Projector (exact erf GELU!)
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
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "nv_defs.hpp"

using namespace nat;
using namespace nv;

namespace {

constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
constexpr uint32_t BAT_CAMS = (NUM_CAMS == 2) ? 2u : 1u;
constexpr uint32_t N_GROUPS = NUM_CAMS / BAT_CAMS;
constexpr uint32_t EPS_S = get_compile_time_arg_val(CT_EPS_S);
constexpr uint32_t EPS_P = get_compile_time_arg_val(CT_EPS_P);

constexpr uint32_t INV_768 = 0x3AAAAAABu;
constexpr uint32_t INV_768_32 = 0x382AAAABu;
constexpr uint32_t INV_3072 = 0x39AAAAABu;
constexpr uint32_t INV_3072_32 = 0x372AAAABu;

#ifdef NAT_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(NAT_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef NAT_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(NAT_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::nat_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, nat_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::nat_exp21_fast_init)); }
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, nat_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::nat_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, nat_recip_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::nat_rsqrt_fast_init)); }
ALWI void fast_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, nat_rsqrt_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

NAT_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
NAT_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
NAT_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
NAT_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
NAT_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
NAT_NOINL void fadd_scalar(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    add_unary_tile(a, bits);
}
NAT_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

template <MathFidelity FID>
NAT_NOINL void mm_k(uint32_t icb, uint32_t wcb, uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(wcb, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, wcb, 0, 2, rp)));
    UNPACK((llk_unpack_AB_matmul_init(icb, wcb, 0, 2, rp, kt)));
    const uint32_t pt = 2 * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(icb, rp * pc * (q + 1));
        }
        cb_wait_front(wcb, pt);
        UNPACK(({
            for (uint32_t k = 0; k < pc; ++k) {
                llk_unpack_AB_matmul(icb, wcb, q * pc + k, 2 * k, 2, rp, kt);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, 2, rp, pc)));
        cb_pop_front(wcb, pt);
    }
}

struct TOp {
    uint32_t kind, what, rpb, kt, piece, np, nitems, epi, wbf16, in0_8, out_8, w_slots, arg0;
    uint32_t a[OA_N];
};

NAT_OS void read_opd(TOp& o) {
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

NAT_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc, nt = 2 * rp;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const bool is8 = (o.out_8 != 0);
    const bool is16 = !is8 && (o.what == W_SQKV || o.what == W_SFC1 || o.what == W_PROJ1 || o.what == W_PROJ2);
    const uint32_t ocb = is8 ? CB_O8 : (is16 ? CB_O16 : CB_O32);
    const uint32_t n16 = (o.epi == E_POS) ? nt : 2u;
    const uint32_t n32 = (o.epi == E_RES_BIAS) ? nt : 0u;

    cb_point(icb, o.a[OA_IN0], nq * rp * pc, o.in0_8 ? T8 : T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * 2 * pc, o.wbf16 ? T16 : T8);
    cb_point(CB_S16, o.a[OA_S16], (o.epi == E_POS) ? (4 * rp) : 4u, T16);
    if (n32) {
        cb_point(CB_S32, o.a[OA_S32], 4 * rp, T32);
    }
    cb_point(ocb, o.a[is8 ? OA_O8 : (is16 ? OA_O16 : OA_O32)], 2 * nt, is8 ? T8 : (is16 ? T16 : T32));

    for (uint32_t s = 0; s < o.np; ++s) {
        cb_wait_front(CB_S16, n16);
        if (n32) {
            cb_wait_front(CB_S32, n32);
        }
        tile_regs_acquire();
        if (o.epi == E_POS) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t i = 0; i < nt; ++i) {
                copy_tile(CB_S16, i, i);
            }
        } else if (o.epi == E_RES_BIAS) {
            reconfig_data_format_srca(CB_S32);
            copy_init(CB_S32);
            for (uint32_t i = 0; i < nt; ++i) {
                copy_tile(CB_S32, i, i);
            }
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            copy_tile(CB_S16, 0, nt);
            copy_tile(CB_S16, 1, nt + 1);
            add_binary_tile_init();
            for (uint32_t r = 0; r < rp; ++r) {
                add_binary_tile(2 * r, nt, 2 * r);
                add_binary_tile(2 * r + 1, nt + 1, 2 * r + 1);
            }
        } else {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                copy_tile(CB_S16, 0, 2 * r);
                copy_tile(CB_S16, 1, 2 * r + 1);
            }
        }
        mm_k<MM_FID>(icb, wcb, rp, kt, pc, nq, s == 0);
        if (o.epi == E_BIAS_GELU_TANH) {
            fast_gelu_init();
            for (uint32_t i = 0; i < nt; ++i) {
                fast_gelu(i);
            }
        } else if (o.epi == E_BIAS_GELU_EXACT) {
            gelu_tile_init<false>();
            for (uint32_t i = 0; i < nt; ++i) {
                gelu_tile<false>(i);
            }
        }
        tile_regs_commit();
        cb_pop_front(CB_S16, n16);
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
    cb_pop_front(icb, rp * kt);
}

NAT_OS void run_norm(const TOp& o) {
    const bool is_proj = (o.what == W_PROJ_LN);
    const bool is_aff = (o.what == W_POSTLN);
    const bool is8 = (o.out_8 != 0);
    const uint32_t ncg = o.arg0;
    const uint32_t in_cb = is_proj ? CB_Q : CB_X32;
    const uint32_t ocb = is8 ? CB_O8 : CB_O16;

    if (is_proj) {
        cb_point(CB_Q, o.a[OA_Q], 8, T16);
    } else {
        cb_point(CB_X32, o.a[OA_X32], 8, T32);
    }
    if (is_aff) {
        cb_point(CB_S16, o.a[OA_S16], 16, T16);
    }
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2 * ncg, T32);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);
    cb_point(ocb, o.a[is8 ? OA_O8 : OA_O16], 8, is8 ? T8 : T16);

    cb_wait_front(in_cb, 8);
    if (is_aff) {
        cb_wait_front(CB_S16, 16);
    }

    // 1. Local partial sum(x^2) and sum(x)
    tile_regs_acquire();
    mul_acc_init(in_cb, in_cb);
    for (uint32_t k = 0; k < 8; ++k) {
        mul_acc(in_cb, in_cb, k, k, 0);
    }
    mm_init_f<MathFidelity::HiFi3>(in_cb, CB_CONST);
    for (uint32_t k = 0; k < 8; ++k) {
        mm_f<MathFidelity::HiFi3>(in_cb, CB_CONST, k, CST_ONES, 1);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 2);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    pack_to(1, CB_O32, 1);
    tile_regs_release();
    cb_push_back(CB_O32, 2);

    // 2. Reduce across ncg groups -> rstd (DST 0) & mean (DST 1)
    cb_wait_front(CB_R, 2 * ncg);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi3>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < ncg; ++g) {
        mm_f<MathFidelity::HiFi3>(CB_R, CB_CONST, 2 * g, CST_ONES, 0);
        mm_f<MathFidelity::HiFi3>(CB_R, CB_CONST, 2 * g + 1, CST_ONES, 1);
    }
    fscale(0, is_proj ? INV_3072 : INV_768);
    fscale(1, is_proj ? INV_3072_32 : INV_768_32);
    fmul(1, 1, 2);
    fsub(0, 2, 0);
    fadd_scalar(0, is_proj ? EPS_P : EPS_S);
    fast_rsqrt_init();
    fast_rsqrt(0);
    tile_regs_commit();
    cb_pop_front(CB_R, 2 * ncg);
    cb_reserve_back(CB_SCR, 2);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    pack_to(1, CB_SCR, 1);
    tile_regs_release();
    cb_push_back(CB_SCR, 2);
    cb_wait_front(CB_SCR, 2);

    // 3. Apply (x - mean) * rstd [and * gamma + beta for W_POSTLN]
    for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
        tile_regs_acquire();
        fpu_sub_init(in_cb, CB_SCR);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_sub(in_cb, CB_SCR, k0 + j, 1, j);
        }
        load(CB_SCR, 0, 4);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 4, j);
        }
        if (is_aff) {
            for (uint32_t j = 0; j < 4; ++j) {
                load(CB_S16, k0 + j, 4);
                fmul(j, 4, j);
                load(CB_S16, 8 + k0 + j, 4);
                fadd(j, 4, j);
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
    cb_pop_front(in_cb, 8);
    if (is_aff) {
        cb_pop_front(CB_S16, 16);
    }
}

NAT_OS void run_attn(const TOp& o) {
    constexpr uint32_t KV_SLOT_T = 2 * S_M * S_HD;
    constexpr uint32_t KV_V = S_M * S_HD;
    cb_point(CB_Q, o.a[OA_Q], 2 * S_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * KV_SLOT_T, T16);
    cb_point(CB_SS, o.a[OA_SS], S_M, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 1, T32);
    cb_point(CB_O16, o.a[OA_O16], 2 * S_HD, T16);

    for (uint32_t bc = 0; bc < o.nitems; ++bc) {
        cb_wait_front(CB_Q, S_HD);
        cb_wait_front(CB_KV, KV_SLOT_T);

        // 1. S = Q @ K^T (8 tiles fit in DST 0..7 in ONE single acquire!)
        cb_reserve_back(CB_SS, S_M);
        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
        for (uint32_t i = 0; i < S_M; ++i) {
            for (uint32_t d = 0; d < S_HD; ++d) {
                mm_f<ATT_FID>(CB_Q, CB_KV, d, i * S_HD + d, i);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SS);
        for (uint32_t i = 0; i < S_M; ++i) {
            pack_tile<true>(i, CB_SS, i);
        }
        tile_regs_release();
        cb_push_back(CB_SS, S_M);
        cb_wait_front(CB_SS, S_M);

        // 2. M = rowmax(S)
        reconfig_data_format(CB_SS, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
        cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        for (uint32_t i = 0; i < S_M; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_M, 0);
        tile_regs_release();
        reduce_uninit(CB_SS);
        cb_push_back(CB_M, 1);
        cb_wait_front(CB_M, 1);

        // 3. P = exp(S - M)
        reconfig_data_format(CB_SS, CB_M);
        sub_bcast_cols_init(CB_SS, CB_M);
        fast_exp_init();
        tile_regs_acquire();
        for (uint32_t i = 0; i < S_M; ++i) {
            sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
            fast_exp(i);
        }
        tile_regs_commit();
        cb_pop_front(CB_SS, S_M);
        cb_reserve_back(CB_SS, S_M);
        tile_regs_wait();
        pack_reconfig_data_format(CB_SS);
        for (uint32_t i = 0; i < S_M; ++i) {
            pack_tile<true>(i, CB_SS, i);
        }
        tile_regs_release();
        cb_push_back(CB_SS, S_M);
        cb_wait_front(CB_SS, S_M);
        cb_pop_front(CB_M, 1);

        // 4. L = 1 / rowsum(P)
        cb_reserve_back(CB_PL, 1);
        tile_regs_acquire();
        reconfig_data_format(CB_CONST, CB_SS);
        MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, S_M)));
        UNPACK(({
            for (uint32_t i = 0; i < S_M; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, S_M);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, S_M)));
        fast_recip_init();
        fast_recip(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_PL, 0);
        tile_regs_release();
        cb_push_back(CB_PL, 1);
        cb_wait_front(CB_PL, 1);

        // 5. O = (P @ V) * L (2 tiles -> CB_O16)
        cb_reserve_back(CB_O16, S_HD);
        tile_regs_acquire();
        reconfig_data_format(CB_KV, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, S_HD, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, S_HD, 1, S_M)));
        UNPACK(({
            for (uint32_t i = 0; i < S_M; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + i * S_HD, S_HD, 1, S_M);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, S_HD, 1, S_M)));
        load(CB_PL, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        pack_tile<true>(0, CB_O16, 0);
        pack_tile<true>(1, CB_O16, 1);
        tile_regs_release();
        cb_push_back(CB_O16, S_HD);

        cb_pop_front(CB_PL, 1);
        cb_pop_front(CB_SS, S_M);
        cb_pop_front(CB_Q, S_HD);
        cb_pop_front(CB_KV, KV_SLOT_T);
    }
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_BASIC_N);
    for (uint32_t grp = 0; grp < N_GROUPS; ++grp) {
        for (uint32_t op = 0; op < N_OPS_GRP; ++op) {
            TOp o{};
            read_opd(o);
            switch (o.kind) {
                case K_MM: run_mm(o); break;
                case K_NORM: run_norm(o); break;
                case K_ATTN: run_attn(o); break;
                default: break;
            }
        }
    }
    cb_pop_front(CB_CONST, CST_BASIC_N);
}
