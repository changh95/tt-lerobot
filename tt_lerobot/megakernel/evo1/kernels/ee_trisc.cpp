// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EVO_EXPERT) TRISC:
//   - Fast branchless SFPI ReLU + degree-8 Chebyshev Horner erf-GELU + fast SFPU exp/rsqrt
//   - 2-core zero-NoC-exchange pure unit LayerNorm (LN1, LN2, LN_OUT all algebraically folded!)
//   - 64-core split-KV parallel cross-attention + 70-core seq_pool_proj + 50-core fc2 + Euler update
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
#include "ee_defs.hpp"

using namespace evo;
using namespace ee;

namespace {

constexpr uint32_t PKT = get_compile_time_arg_val(CT_PKT);
constexpr uint32_t PK_RPB = get_compile_time_arg_val(CT_PK_RPB);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_ED = get_compile_time_arg_val(CT_INV_ED);
constexpr uint32_t XATTN_NP = ceil_div(PKT, 6);

#ifdef EVO_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(EVO_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi3;
#endif
#ifdef EVO_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(EVO_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi3;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::evo_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, evo_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_relu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::relu_min>(sfpu::evo_relu_fast_init)); }
ALWI void fast_relu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, evo_relu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

template <uint32_t CT_DIM, uint32_t RT_DIM>
EVO_NOINL void mm_block(uint32_t in0, uint32_t wcb, uint32_t kt) {
    reconfig_data_format(wcb, in0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(in0, wcb, 0, CT_DIM, RT_DIM)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, CT_DIM, RT_DIM, kt)));
    for (uint32_t k = 0; k < kt; ++k) {
        UNPACK((llk_unpack_AB_matmul(in0, wcb, k, CT_DIM * k, CT_DIM, RT_DIM, kt)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, CT_DIM, RT_DIM)));
    }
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

EVO_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
EVO_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
EVO_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
EVO_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
EVO_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
EVO_NOINL void fexp(uint32_t a) {
    exp_tile_init<true>();
    exp_tile<true>(a);
}
EVO_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
EVO_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
EVO_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, layer, step, arg0, arg1, arg2;
    uint32_t a[OA_N];
};

EVO_OS void read_opd(TOp& o) {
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

EVO_OS void run_state1(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], 1, T16);
    cb_point(CB_W, o.a[OA_W], 1, T8);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O16, o.a[OA_O16], 1, T16);
    cb_wait_front(CB_IN0, 1);
    cb_wait_front(CB_W, 1);
    cb_wait_front(CB_S16, 1);
    tile_regs_acquire();
    load(CB_S16, 0, 0);
    mm_block<1, 1>(CB_IN0, CB_W, 1);
    fast_relu_init();
    fast_relu(0);
    tile_regs_commit();
    cb_reserve_back(CB_O16, 1);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);
    cb_pop_front(CB_IN0, 1);
    cb_pop_front(CB_W, 1);
    cb_pop_front(CB_S16, 1);
}

EVO_OS void run_state2(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], E_MLP, T16);
    cb_point(CB_W, o.a[OA_W], E_MLP, T8);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O16, o.a[OA_O16], 1, T16);
    cb_wait_front(CB_IN0, E_MLP);
    cb_wait_front(CB_W, E_MLP);
    cb_wait_front(CB_S16, 1);
    tile_regs_acquire();
    load(CB_S16, 0, 0);
    mm_block<1, 1>(CB_IN0, CB_W, E_MLP);
    tile_regs_commit();
    cb_reserve_back(CB_O16, 1);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);
    cb_pop_front(CB_IN0, E_MLP);
    cb_pop_front(CB_W, E_MLP);
    cb_pop_front(CB_S16, 1);
}

EVO_OS void run_prekv(const TOp& o) {
    constexpr uint32_t pc = PREKV_PIECE, nq = E_D / pc, pt = 2 * pc;
    const uint32_t np = o.arg0, w_slots = o.arg2;
    cb_point(CB_IN0, o.a[OA_IN0], PK_RPB * E_D, T16);
    cb_point(CB_W, o.a[OA_W], w_slots * pt, T8);
    cb_point(CB_S16, o.a[OA_S16], 16, T16);
    cb_point(CB_O8, o.a[OA_O16], 4 * PK_RPB, T8);
    for (uint32_t s = 0; s < np; ++s) {
        cb_wait_front(CB_S16, 2);
        tile_regs_acquire();
        for (uint32_t r = 0; r < PK_RPB; ++r) {
            load(CB_S16, 0, 2 * r);
            load(CB_S16, 1, 2 * r + 1);
        }
        reconfig_data_format(CB_W, CB_IN0);
        MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, CB_W, 0, 2, PK_RPB)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W, 0, 2, PK_RPB, E_D)));
        for (uint32_t q = 0; q < nq; ++q) {
            if (s == 0) {
                cb_wait_front(CB_IN0, PK_RPB * pc * (q + 1));
            }
            cb_wait_front(CB_W, pt);
            for (uint32_t k = 0; k < pc; ++k) {
                UNPACK((llk_unpack_AB_matmul(CB_IN0, CB_W, q * pc + k, 2 * k, 2, PK_RPB, E_D)));
                MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, 2, PK_RPB)));
            }
            cb_pop_front(CB_W, pt);
        }
        tile_regs_commit();
        cb_pop_front(CB_S16, 2);
        cb_reserve_back(CB_O8, 2 * PK_RPB);
        tile_regs_wait();
        for (uint32_t i = 0; i < 2 * PK_RPB; ++i) {
            pack_to(i, CB_O8, i);
        }
        tile_regs_release();
        cb_push_back(CB_O8, 2 * PK_RPB);
    }
    cb_pop_front(CB_IN0, PK_RPB * E_D);
}

EVO_OS void run_act1(const TOp& o) {
    const uint32_t icb = (o.step == 0) ? CB_X32 : CB_IN0;
    if (o.step == 0) {
        cb_point(CB_X32, o.a[OA_X32], RT, T32);
    } else {
        cb_point(CB_IN0, o.a[OA_IN0], RT, T16);
    }
    cb_point(CB_W, o.a[OA_W], 1, T8);
    cb_point(CB_S16, o.a[OA_S16], 1 + RT, T16);
    cb_point(CB_O16, o.a[OA_O16], RT, T16);
    cb_wait_front(icb, RT);
    cb_wait_front(CB_W, 1);
    cb_wait_front(CB_S16, 1 + RT);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_S16, 0, r);
    }
    mm_block<1, RT>(icb, CB_W, 1);
    fast_relu_init();
    for (uint32_t r = 0; r < RT; ++r) {
        fast_relu(r);
    }
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_S16, 1 + r, RT + r);
        fadd(r, RT + r, r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O16, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_O16, r);
    }
    tile_regs_release();
    cb_push_back(CB_O16, RT);
    cb_pop_front(icb, RT);
    cb_pop_front(CB_W, 1);
    cb_pop_front(CB_S16, 1 + RT);
}

EVO_OS void run_act2(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W, o.a[OA_W], E_D, T8);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O16, o.a[OA_O16], RT, T16);
    cb_wait_front(CB_IN0, RT * E_D);
    cb_wait_front(CB_W, E_D);
    cb_wait_front(CB_S16, 1);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_S16, 0, r);
    }
    mm_block<1, RT>(CB_IN0, CB_W, E_D);
    fast_relu_init();
    for (uint32_t r = 0; r < RT; ++r) {
        fast_relu(r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O16, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_O16, r);
    }
    tile_regs_release();
    cb_push_back(CB_O16, RT);
    cb_pop_front(CB_IN0, RT * E_D);
    cb_pop_front(CB_W, E_D);
    cb_pop_front(CB_S16, 1);
}

EVO_OS void run_act3(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W, o.a[OA_W], E_D, T8);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O32, o.a[OA_O32], RT, T32);
    cb_wait_front(CB_IN0, RT * E_D);
    cb_wait_front(CB_W, E_D);
    cb_wait_front(CB_S16, 1);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_S16, 0, r);
    }
    mm_block<1, RT>(CB_IN0, CB_W, E_D);
    tile_regs_commit();
    cb_reserve_back(CB_O32, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_O32, RT);
    cb_pop_front(CB_IN0, RT * E_D);
    cb_pop_front(CB_W, E_D);
    cb_pop_front(CB_S16, 1);
}

// 2-core pure unit LayerNorm (all 28 fp32 tiles local -> packs 28 contiguous bf16 tiles for 1 single 56 KB mcast!)
EVO_HOT void run_ln(const TOp& o) {
    cb_point(CB_X32, o.a[OA_X32], E_D, T32);
    cb_point(CB_O16, o.a[OA_O16], E_D, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2, T32);

    cb_wait_front(CB_X32, E_D);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < E_D; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    mm_init_f<MathFidelity::HiFi4>(CB_X32, CB_CONST);
    for (uint32_t k = 0; k < E_D; ++k) {
        mm_f<MathFidelity::HiFi4>(CB_X32, CB_CONST, k, CST_ONES, 1);
    }
    tile_regs_commit();
    cb_reserve_back(CB_R, 2);
    tile_regs_wait();
    pack_to(0, CB_R, 0);
    pack_to(1, CB_R, 1);
    tile_regs_release();
    cb_push_back(CB_R, 2);

    cb_wait_front(CB_R, 2);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_R, CB_CONST);
    mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, 0, CST_ONES, 0);
    mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, 1, CST_IDENT, 1);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_ED);
    mul_unary_tile(1, INV_ED);
    fmul(1, 1, 2);
    fsub(0, 2, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_E);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(CB_R, 2);
    cb_reserve_back(CB_SCR, 2);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    pack_to(1, CB_SCR, 1);
    tile_regs_release();
    cb_push_back(CB_SCR, 2);
    cb_wait_front(CB_SCR, 2);

    cb_reserve_back(CB_O16, E_D);
    for (uint32_t b = 0; b < 4; ++b) {
        const uint32_t k0 = b * 7;
        tile_regs_acquire();
        fpu_sub_init(CB_X32, CB_SCR);
        for (uint32_t j = 0; j < 7; ++j) {
            fpu_sub(CB_X32, CB_SCR, k0 + j, 1, j);
        }
        load(CB_SCR, 0, 7);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 7; ++j) {
            mul_binary_tile(j, 7, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 7; ++j) {
            pack_to(j, CB_O16, k0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(CB_O16, E_D);
    cb_pop_front(CB_SCR, 2);
    cb_pop_front(CB_X32, E_D);
}

EVO_OS void run_q(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W, o.a[OA_W], 2 * E_D, T8);
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_O16, o.a[OA_O16], 2 * RT, T16);
    cb_wait_front(CB_IN0, RT * E_D);
    cb_wait_front(CB_W, 2 * E_D);
    cb_wait_front(CB_S16, 2);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_S16, 0, 2 * r);
        load(CB_S16, 1, 2 * r + 1);
    }
    mm_block<2, RT>(CB_IN0, CB_W, E_D);
    tile_regs_commit();
    cb_reserve_back(CB_O16, 2 * RT);
    tile_regs_wait();
    for (uint32_t i = 0; i < 2 * RT; ++i) {
        pack_to(i, CB_O16, i);
    }
    tile_regs_release();
    cb_push_back(CB_O16, 2 * RT);
    cb_pop_front(CB_IN0, RT * E_D);
    cb_pop_front(CB_W, 2 * E_D);
    cb_pop_front(CB_S16, 2);
}

EVO_HOT void run_xattn(const TOp& o) {
    const uint32_t n = o.arg0;
    const bool is_owner = (o.arg1 != 0);
    const uint32_t kv_v = n * E_HD;

    cb_point(CB_Q, o.a[OA_Q], E_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * 6 * E_HD, T8);
    cb_point(CB_MSK, o.a[OA_MSK], 6, T16);
    cb_point(CB_SS, o.a[OA_SS], n, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_OP, o.a[OA_OP], E_HD, T16);
    cb_point(CB_PM, o.a[OA_PM], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 1, T32);

    cb_wait_front(CB_Q, E_HD);
    cb_wait_front(CB_KV, 2 * n * E_HD);
    cb_wait_front(CB_MSK, n);

    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_KV, d, i * E_HD + d, i);
        }
    }
    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK, CST_IDENT, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_to(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);
    cb_pop_front(CB_MSK, n);
    cb_pop_front(CB_Q, E_HD);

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

    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        exp_tile<true>(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_reserve_back(CB_SS, n);
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_to(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);
    cb_pop_front(CB_M, 1);

    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);

    cb_reserve_back(CB_OP, E_HD);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SS, CB_KV);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_SS, CB_KV, i, kv_v + i * E_HD + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_OP, d);
    }
    tile_regs_release();
    cb_push_back(CB_OP, E_HD);
    cb_pop_front(CB_SS, n);
    cb_pop_front(CB_KV, 2 * n * E_HD);

    if (is_owner) {
        cb_point(CB_IN0, o.a[OA_IN0], XATTN_NP * E_HD, T16);
        cb_point(CB_S16, o.a[OA_S16], XATTN_NP, T16);
        cb_point(CB_PART, o.a[OA_PART], XATTN_NP, T32);
        cb_point(CB_D, o.a[OA_D], XATTN_NP, T32);
        cb_point(CB_O16, o.a[OA_O16], E_HD, T16);

        cb_wait_front(CB_IN0, XATTN_NP * E_HD);
        cb_wait_front(CB_S16, XATTN_NP);
        cb_wait_front(CB_PART, XATTN_NP);
        cb_reserve_back(CB_D, XATTN_NP);
        tile_regs_acquire();
        load(CB_S16, 0, 0);
        for (uint32_t i = 1; i < XATTN_NP; ++i) {
            load(CB_S16, i, 1);
            fmax(0, 1, 0);
        }
        for (uint32_t i = 0; i < XATTN_NP; ++i) {
            load(CB_S16, i, 1 + i);
            fsub(1 + i, 0, 1 + i);
            fexp(1 + i);
        }
        load(CB_PART, 0, 0);
        fmul(0, 1, 0);
        for (uint32_t i = 1; i < XATTN_NP; ++i) {
            load(CB_PART, i, 7);
            fmul(7, 1 + i, 7);
            fadd(0, 7, 0);
        }
        frecip(0);
        for (uint32_t i = 0; i < XATTN_NP; ++i) {
            fmul(1 + i, 0, 1 + i);
        }
        load(CB_CONST, CST_IDENT, 0);
        for (uint32_t i = 0; i < XATTN_NP; ++i) {
            fmul(1 + i, 0, 1 + i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < XATTN_NP; ++i) {
            pack_to(1 + i, CB_D, i);
        }
        tile_regs_release();
        cb_push_back(CB_D, XATTN_NP);
        cb_wait_front(CB_D, XATTN_NP);

        cb_reserve_back(CB_O16, E_HD);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_D, CB_IN0);
        for (uint32_t i = 0; i < XATTN_NP; ++i) {
            for (uint32_t d = 0; d < E_HD; ++d) {
                mm_f<MathFidelity::HiFi4>(CB_D, CB_IN0, i, i * E_HD + d, d);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < E_HD; ++d) {
            pack_to(d, CB_O16, d);
        }
        tile_regs_release();
        cb_push_back(CB_O16, E_HD);
        cb_pop_front(CB_D, XATTN_NP);
        cb_pop_front(CB_IN0, XATTN_NP * E_HD);
        cb_pop_front(CB_S16, XATTN_NP);
        cb_pop_front(CB_PART, XATTN_NP);
    }
}

EVO_OS void run_o(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_NATT, T16);
    cb_point(CB_W, o.a[OA_W], E_NATT, T8);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_S32, o.a[OA_S32], RT, T32);
    cb_point(CB_O32, o.a[OA_O32], RT, T32);
    cb_wait_front(CB_IN0, RT * E_NATT);
    cb_wait_front(CB_W, E_NATT);
    cb_wait_front(CB_S16, 1);
    cb_wait_front(CB_S32, RT);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_S32, r, r);
    }
    mm_block<1, RT>(CB_IN0, CB_W, E_NATT);
    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_S16);
    for (uint32_t r = 0; r < RT; ++r) {
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 0, r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_O32, RT);
    cb_pop_front(CB_IN0, RT * E_NATT);
    cb_pop_front(CB_W, E_NATT);
    cb_pop_front(CB_S16, 1);
    cb_pop_front(CB_S32, RT);
}

EVO_OS void run_ff1(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W, o.a[OA_W], 2 * E_D, T8);
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_O16, o.a[OA_O16], 2 * RT, T16);
    cb_wait_front(CB_IN0, RT * E_D);
    cb_wait_front(CB_W, 2 * E_D);
    cb_wait_front(CB_S16, 2);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_S16, 0, 2 * r);
        load(CB_S16, 1, 2 * r + 1);
    }
    mm_block<2, RT>(CB_IN0, CB_W, E_D);
    fast_gelu_init();
    for (uint32_t i = 0; i < 2 * RT; ++i) {
        fast_gelu(i);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O16, 2 * RT);
    tile_regs_wait();
    for (uint32_t i = 0; i < 2 * RT; ++i) {
        pack_to(i, CB_O16, i);
    }
    tile_regs_release();
    cb_push_back(CB_O16, 2 * RT);
    cb_pop_front(CB_IN0, RT * E_D);
    cb_pop_front(CB_W, 2 * E_D);
    cb_pop_front(CB_S16, 2);
}

EVO_OS void run_ff2(const TOp& o) {
    const uint32_t kg = o.arg0;
    cb_point(CB_IN0, o.a[OA_IN0], RT * FF2_K, T16);
    cb_point(CB_W, o.a[OA_W], 2 * FF2_K, T8);
    cb_point(CB_O32, o.a[OA_O32], 2 * RT, T32);
    if (kg == 0) {
        cb_point(CB_S16, o.a[OA_S16], 2, T16);
        cb_point(CB_S32, o.a[OA_S32], 2 * RT, T32);
        cb_point(CB_PART, o.a[OA_PART], (FF2_KG - 1) * 2 * RT, T32);
    }
    cb_wait_front(CB_IN0, RT * FF2_K);
    cb_wait_front(CB_W, 2 * FF2_K);
    if (kg == 0) {
        cb_wait_front(CB_S16, 2);
        cb_wait_front(CB_S32, 2 * RT);
    }
    tile_regs_acquire();
    if (kg == 0) {
        for (uint32_t i = 0; i < 2 * RT; ++i) {
            load(CB_S32, i, i);
        }
    }
    mm_block<2, RT>(CB_IN0, CB_W, FF2_K);
    if (kg == 0) {
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_S16);
        for (uint32_t r = 0; r < RT; ++r) {
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 0, 2 * r);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 1, 2 * r + 1);
        }
        cb_wait_front(CB_PART, (FF2_KG - 1) * 2 * RT);
        for (uint32_t p = 0; p < FF2_KG - 1; ++p) {
            for (uint32_t i = 0; i < 2 * RT; ++i) {
                load(CB_PART, p * 2 * RT + i, 7);
                fadd(i, 7, i);
            }
        }
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 2 * RT);
    tile_regs_wait();
    for (uint32_t i = 0; i < 2 * RT; ++i) {
        pack_to(i, CB_O32, i);
    }
    tile_regs_release();
    cb_push_back(CB_O32, 2 * RT);
    cb_pop_front(CB_IN0, RT * FF2_K);
    cb_pop_front(CB_W, 2 * FF2_K);
    if (kg == 0) {
        cb_pop_front(CB_S16, 2);
        cb_pop_front(CB_S32, 2 * RT);
        cb_pop_front(CB_PART, (FF2_KG - 1) * 2 * RT);
    }
}

EVO_OS void run_pool(const TOp& o) {
    const uint32_t kg = o.arg0;
    cb_point(CB_IN0, o.a[OA_IN0], 2 * POOL_CH, T16);
    cb_point(CB_W, o.a[OA_W], 2 * 2 * POOL_CH, T8);
    if (kg == 0) {
        cb_point(CB_S16, o.a[OA_S16], 2, T16);
        cb_point(CB_PART, o.a[OA_PART], (POOL_KG - 1) * 2, T32);
        cb_point(CB_O16, o.a[OA_O16], 2, T16);
        cb_wait_front(CB_S16, 2);
    } else {
        cb_point(CB_O32, o.a[OA_O32], 2, T32);
    }

    tile_regs_acquire();
    if (kg == 0) {
        load(CB_S16, 0, 0);
        load(CB_S16, 1, 1);
    }
    reconfig_data_format(CB_W, CB_IN0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, CB_W, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W, 0, 2, 1, POOL_CH)));
    for (uint32_t c = 0; c < POOL_ROWS * 2; ++c) {
        cb_wait_front(CB_IN0, POOL_CH);
        cb_wait_front(CB_W, 2 * POOL_CH);
        for (uint32_t k = 0; k < POOL_CH; ++k) {
            UNPACK((llk_unpack_AB_matmul(CB_IN0, CB_W, k, 2 * k, 2, 1, POOL_CH)));
            MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, 2, 1)));
        }
        cb_pop_front(CB_IN0, POOL_CH);
        cb_pop_front(CB_W, 2 * POOL_CH);
    }
    if (kg == 0) {
        cb_wait_front(CB_PART, (POOL_KG - 1) * 2);
        for (uint32_t i = 0; i < POOL_KG - 1; ++i) {
            load(CB_PART, 2 * i + 0, 6);
            fadd(0, 6, 0);
            load(CB_PART, 2 * i + 1, 7);
            fadd(1, 7, 1);
        }
    }
    tile_regs_commit();
    if (kg == 0) {
        cb_pop_front(CB_S16, 2);
        cb_pop_front(CB_PART, (POOL_KG - 1) * 2);
        cb_reserve_back(CB_O16, 2);
        tile_regs_wait();
        pack_to(0, CB_O16, 0);
        pack_to(1, CB_O16, 1);
        tile_regs_release();
        cb_push_back(CB_O16, 2);
    } else {
        cb_reserve_back(CB_O32, 2);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        pack_to(1, CB_O32, 1);
        tile_regs_release();
        cb_push_back(CB_O32, 2);
    }
}

EVO_OS void run_mlp1(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], E_D, T16);
    cb_point(CB_W, o.a[OA_W], 2 * E_D, T8);
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_O16, o.a[OA_O16], 2, T16);
    cb_wait_front(CB_IN0, E_D);
    cb_wait_front(CB_W, 2 * E_D);
    cb_wait_front(CB_S16, 2);
    tile_regs_acquire();
    load(CB_S16, 0, 0);
    load(CB_S16, 1, 1);
    mm_block<2, 1>(CB_IN0, CB_W, E_D);
    fast_relu_init();
    fast_relu(0);
    fast_relu(1);
    tile_regs_commit();
    cb_reserve_back(CB_O16, 2);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    pack_to(1, CB_O16, 1);
    tile_regs_release();
    cb_push_back(CB_O16, 2);
    cb_pop_front(CB_IN0, E_D);
    cb_pop_front(CB_W, 2 * E_D);
    cb_pop_front(CB_S16, 2);
}

EVO_OS void run_mlp2(const TOp& o, uint32_t dt_bits) {
    const bool do_euler = (o.arg0 != 0);
    cb_point(CB_IN0, o.a[OA_IN0], E_MLP, T16);
    cb_point(CB_W, o.a[OA_W], E_MLP, T8);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);

    cb_wait_front(CB_IN0, E_MLP);
    cb_wait_front(CB_W, E_MLP);
    cb_wait_front(CB_S16, 1);
    tile_regs_acquire();
    load(CB_S16, 0, 0);
    mm_block<1, 1>(CB_IN0, CB_W, E_MLP);
    tile_regs_commit();
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);
    cb_pop_front(CB_IN0, E_MLP);
    cb_pop_front(CB_W, E_MLP);
    cb_pop_front(CB_S16, 1);

    if (do_euler) {
        cb_point(CB_S32, o.a[OA_S32], 1, T32);
        cb_point(CB_PART, o.a[OA_PART], 1, T32);
        cb_point(CB_O16, o.a[OA_O16], 1, T16);
        cb_wait_front(CB_S32, 1);
        cb_wait_front(CB_PART, 1);
        tile_regs_acquire();
        load(CB_PART, 0, 0);
        fscale(0, dt_bits);
        load(CB_S32, 0, 1);
        fadd(0, 1, 0);
        tile_regs_commit();
        cb_reserve_back(CB_O32, 1);
        cb_reserve_back(CB_O16, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        pack_to(0, CB_O16, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
        cb_push_back(CB_O16, 1);
        cb_pop_front(CB_S32, 1);
        cb_pop_front(CB_PART, 1);
    }
}

EVO_OS void dispatch(const TOp& o, uint32_t dt_bits) {
    switch (o.kind) {
        case K_STATE1: run_state1(o); break;
        case K_STATE2: run_state2(o); break;
        case K_PREKV: run_prekv(o); break;
        case K_ACT1: run_act1(o); break;
        case K_ACT2: run_act2(o); break;
        case K_ACT3: run_act3(o); break;
        case K_LN: run_ln(o); break;
        case K_Q: run_q(o); break;
        case K_XATTN: run_xattn(o); break;
        case K_O: run_o(o); break;
        case K_FF1: run_ff1(o); break;
        case K_FF2: run_ff2(o); break;
        case K_POOL: run_pool(o); break;
        case K_MLP1: run_mlp1(o); break;
        case K_MLP2: run_mlp2(o, dt_bits); break;
        default: break;
    }
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W, CB_O16);
    cb_wait_front(CB_CONST, CST_N);

    cb_wait_front(CB_OPD, 1);
    const uint32_t num_steps = read_tile_value(CB_OPD, 0, 0);
    const uint32_t dt_bits = read_tile_value(CB_OPD, 0, 1);
    cb_pop_front(CB_OPD, 1);

    TOp o;
    for (uint32_t op = 0; op < N_OPS_ONCE; ++op) {
        read_opd(o);
        dispatch(o, dt_bits);
    }
    for (uint32_t step = 0; step < num_steps; ++step) {
        for (uint32_t op = 0; op < N_OPS_STEP; ++op) {
            read_opd(o);
            dispatch(o, dt_bits);
        }
    }
    cb_pop_front(CB_CONST, CST_N);
}
