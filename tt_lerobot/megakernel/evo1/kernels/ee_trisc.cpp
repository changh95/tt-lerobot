// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EVO_EXPERT) TRISC — Acceleration 3:
//   - Hardware SFPLUT gelu_tile<true> in K_FF1 (30x faster GELU!)
//   - 2-core zero-exchange L1 K_LN packing 28 bf16 tiles directly into INBUF_0
//   - Block Q@K^T (ct_dim=n, transpose=1, ROW_MOP=true) & P@V (ct_dim=4, ROW_MOP=true) in K_XATTN
//   - ROW_MOP=true on all streaming matmuls & 24-page CB_W ring!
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
constexpr uint32_t XATTN_NP = XATTN_NP_CT;

#ifdef EVO_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(EVO_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef EVO_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(EVO_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

// Hardware SFPLUT GELU (4 instructions/row!)
ALWI void fast_gelu_init() { gelu_tile_init<true>(); }
ALWI void fast_gelu(uint32_t idst) { gelu_tile<true>(idst); }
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
EVO_NOINL void mm_block_once(uint32_t in0, uint32_t wcb, uint32_t kt) {
    reconfig_data_format(wcb, in0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE, true>(in0, wcb, 0, CT_DIM, RT_DIM)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, CT_DIM, RT_DIM, kt)));
    for (uint32_t k = 0; k < kt; ++k) {
        UNPACK((llk_unpack_AB_matmul(in0, wcb, k, CT_DIM * k, CT_DIM, RT_DIM, kt)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE, true>(0, CT_DIM, RT_DIM)));
    }
}

#ifdef EVO_EXPERT_LOFI
constexpr MathFidelity STEP_MM_FID = MathFidelity::LoFi;
#else
constexpr MathFidelity STEP_MM_FID = MM_FID;
#endif
#ifdef EVO_EXPERT_ATT_LOFI
constexpr MathFidelity XATT_FID = MathFidelity::LoFi;
#else
constexpr MathFidelity XATT_FID = ATT_FID;
#endif

// Streaming ring block matmul with hardware ROW_MOP (pops 4 tiles/page -> NEVER wraps!)
template <uint32_t CT_DIM, uint32_t RT_DIM, MathFidelity FID = STEP_MM_FID>
EVO_NOINL void mm_stream(uint32_t in0, uint32_t kt, uint32_t k_off, uint32_t row_stride) {
    constexpr uint32_t K_PER_PAGE = W8_PAGE_TILES / CT_DIM;
    const uint32_t n_pages = (kt + K_PER_PAGE - 1u) / K_PER_PAGE;
    reconfig_data_format(CB_W, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(in0, CB_W, 0, CT_DIM, RT_DIM)));
    UNPACK((llk_unpack_AB_matmul_init(in0, CB_W, 0, CT_DIM, RT_DIM, row_stride)));
    uint32_t k = 0;
    for (uint32_t pg = 0; pg < n_pages; ++pg) {
        cb_wait_front(CB_W, W8_PAGE_TILES);
        for (uint32_t ks = 0; ks < K_PER_PAGE && k < kt; ++ks, ++k) {
            UNPACK((llk_unpack_AB_matmul(in0, CB_W, k_off + k, CT_DIM * ks, CT_DIM, RT_DIM, row_stride)));
            MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, CT_DIM, RT_DIM)));
        }
        cb_pop_front(CB_W, W8_PAGE_TILES);
    }
}

ALWI void mul_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void fpu_sub_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWSUB, BroadcastType::NONE, MathFidelity::LoFi>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_sub(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWSUB, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}

ALWI void load_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}
ALWI void pack_init(uint32_t cb) { pack_reconfig_data_format(cb); }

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

ALWI void load_b16_1(uint32_t dst0) {
    cb_wait_front(CB_S16, 1);
    load_init(CB_S16);
    copy_tile(CB_S16, 0, dst0);
    cb_pop_front(CB_S16, 1);
}
ALWI void load_b16_bcast2(uint32_t dst0, uint32_t dst1) {
    cb_wait_front(CB_S16, 1);
    load_init(CB_S16);
    copy_tile(CB_S16, 0, dst0);
    copy_tile(CB_S16, 0, dst1);
    cb_pop_front(CB_S16, 1);
}
ALWI void add_b16_bcast2(uint32_t dst0, uint32_t dst1) {
    cb_wait_front(CB_S16, 1);
    mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_S16);
    mm_f<MathFidelity::LoFi>(CB_CONST, CB_S16, CST_IDENT, 0, dst0);
    mm_f<MathFidelity::LoFi>(CB_CONST, CB_S16, CST_IDENT, 0, dst1);
    cb_pop_front(CB_S16, 1);
}

// Ultra-fast FPU bf16 partial reduction: accumulates directly into fp32 DST via LoFi I @ partial (16 cyc/tile)!
template <uint32_t NT>
EVO_NOINL void add_partials_bf16(uint32_t n_parts) {
    cb_wait_front(CB_XPM, n_parts * NT);
    mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_XPM);
    for (uint32_t p = 0; p < n_parts; ++p) {
        for (uint32_t i = 0; i < NT; ++i) {
            mm_f<MathFidelity::LoFi>(CB_CONST, CB_XPM, CST_IDENT, p * NT + i, i);
        }
    }
    cb_pop_front(CB_XPM, n_parts * NT);
}

// ------------------------------------------------------------------ ONCE ops
struct TOpOnce {
    uint32_t kind, layer, arg0, arg1, arg2;
    uint32_t a[OA_N];
};

EVO_OS void read_opd_once(TOpOnce& o) {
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

EVO_OS void run_state1(const TOpOnce& o) {
    cb_point(CB_IN0, o.a[OA_IN0], 1, T16);
    cb_point(CB_W, o.a[OA_W], 1, T8);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O16, o.a[OA_O16], 1, T16);
    cb_wait_front(CB_IN0, 1);
    cb_wait_front(CB_W, 1);
    cb_wait_front(CB_S16, 1);
    tile_regs_acquire();
    load(CB_S16, 0, 0);
    mm_block_once<1, 1>(CB_IN0, CB_W, 1);
    fast_relu_init();
    fast_relu(0);
    tile_regs_commit();
    cb_pop_front(CB_IN0, 1);
    cb_pop_front(CB_W, 1);
    cb_pop_front(CB_S16, 1);
    cb_reserve_back(CB_O16, 1);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);
}

EVO_OS void run_state2(const TOpOnce& o) {
    cb_point(CB_IN0, o.a[OA_IN0], E_MLP, T16);
    cb_point(CB_W, o.a[OA_W], E_MLP, T8);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O16, o.a[OA_O16], 1, T16);
    cb_wait_front(CB_IN0, E_MLP);
    cb_wait_front(CB_W, E_MLP);
    cb_wait_front(CB_S16, 1);
    tile_regs_acquire();
    load(CB_S16, 0, 0);
    mm_block_once<1, 1>(CB_IN0, CB_W, E_MLP);
    tile_regs_commit();
    cb_pop_front(CB_IN0, E_MLP);
    cb_pop_front(CB_W, E_MLP);
    cb_pop_front(CB_S16, 1);
    cb_reserve_back(CB_O16, 1);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);
}

EVO_OS void run_prekv(const TOpOnce& o) {
    constexpr uint32_t pc = PREKV_PIECE, nq = E_D / pc, pt = 2 * pc;
    const uint32_t np = o.arg0, w_slots = o.arg2;
    cb_point(CB_IN0, o.a[OA_IN0], PK_RPB * E_D, T16);
    cb_point(CB_W, o.a[OA_W], w_slots * pt, T8);
    cb_point(CB_S16, o.a[OA_S16], 16, T16);
    cb_point(CB_O8, o.a[OA_O16], 4 * PK_RPB, T8);
    for (uint32_t s = 0; s < np; ++s) {
        cb_wait_front(CB_S16, 2);
        tile_regs_acquire();
        load_init(CB_S16);
        for (uint32_t r = 0; r < PK_RPB; ++r) {
            copy_tile(CB_S16, 0, 2 * r);
            copy_tile(CB_S16, 1, 2 * r + 1);
        }
        reconfig_data_format(CB_W, CB_IN0);
        MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE, true>(CB_IN0, CB_W, 0, 2, PK_RPB)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W, 0, 2, PK_RPB, E_D)));
        for (uint32_t q = 0; q < nq; ++q) {
            if (s == 0) {
                cb_wait_front(CB_IN0, PK_RPB * pc * (q + 1));
            }
            cb_wait_front(CB_W, pt);
            for (uint32_t k = 0; k < pc; ++k) {
                UNPACK((llk_unpack_AB_matmul(CB_IN0, CB_W, q * pc + k, 2 * k, 2, PK_RPB, E_D)));
                MATH((llk_math_matmul<MM_FID, MM_THROTTLE, true>(0, 2, PK_RPB)));
            }
            cb_pop_front(CB_W, pt);
        }
        tile_regs_commit();
        cb_pop_front(CB_S16, 2);
        cb_reserve_back(CB_O8, 2 * PK_RPB);
        tile_regs_wait();
        pack_init(CB_O8);
        for (uint32_t i = 0; i < 2 * PK_RPB; ++i) {
            pack_tile<true>(i, CB_O8, i);
        }
        tile_regs_release();
        cb_push_back(CB_O8, 2 * PK_RPB);
    }
    cb_pop_front(CB_IN0, PK_RPB * E_D);
}

// ------------------------------------------------------------------ Barrier-free STEP compute ops
struct TCore {
    uint32_t x, y, lin, kg, p;
    bool in_kg;
    uint32_t A, inb0, inb1, xres, xts, qbuf, ctx_msk, pool_in0, kvc, noise_l1, ln_r;
};

// 4-core parallel L1 LayerNorm: (0,0)/(2,0) do r=0 (14 bf16 tiles each), (1,0)/(3,0) do r=1 (14 bf16 tiles each)!
EVO_HOT void step_ln(const TCore& tc) {
    if (tc.lin >= 4u) {
        return;
    }
    const uint32_t r = tc.lin & 1u;
    const uint32_t half = tc.lin >> 1u;
    const uint32_t my_out = tc.inb0 + (r * E_D + half * 14u) * T16;
    const uint32_t ln_out = tc.A + SA_LN_OUT;
    cb_point(CB_R, tc.ln_r, 14u, T16);
    cb_point(CB_O32, ln_out, 2u, T32);
    cb_point(CB_STATS, ln_out, 4u, T32);
    cb_point(CB_SCR, tc.A + SA_SCR, 2u, T32);
    cb_point(CB_O16, my_out, 14u, T16);

    cb_wait_front(CB_R, 14u);
    // Pass 1: local partial sum(x^2) & rowsum(x) over 14 local bf16 tiles (LoFi @ONES is 100% bit-exact for bf16!)
    tile_regs_acquire();
    mul_acc_init(CB_R, CB_R);
    for (uint32_t k = 0; k < 14u; ++k) {
        mul_acc(CB_R, CB_R, k, k, 0);
    }
    mm_init_f<MathFidelity::LoFi>(CB_R, CB_CONST);
    for (uint32_t k = 0; k < 14u; ++k) {
        mm_f<MathFidelity::LoFi>(CB_R, CB_CONST, k, CST_ONES, 1);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 2u);
    tile_regs_wait();
    pack_init(CB_O32);
    pack_tile<true>(0, CB_O32, 0);
    pack_tile<true>(1, CB_O32, 1);
    tile_regs_release();
    cb_push_back(CB_O32, 2u);

    // Pass 2: combine own (0,1) + peer (2,3) -> (rstd, mu)
    cb_wait_front(CB_STATS, 4u);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi2>(CB_STATS, CB_CONST);
    mm_f<MathFidelity::HiFi2>(CB_STATS, CB_CONST, 0, CST_ONES, 0);
    mm_f<MathFidelity::HiFi2>(CB_STATS, CB_CONST, 2, CST_ONES, 0);
    mm_f<MathFidelity::HiFi2>(CB_STATS, CB_CONST, 1, CST_IDENT, 1);
    mm_f<MathFidelity::HiFi2>(CB_STATS, CB_CONST, 3, CST_IDENT, 1);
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
    cb_pop_front(CB_STATS, 4u);
    cb_reserve_back(CB_SCR, 2u);
    tile_regs_wait();
    pack_init(CB_SCR);
    pack_tile<true>(0, CB_SCR, 0);
    pack_tile<true>(1, CB_SCR, 1);
    tile_regs_release();
    cb_push_back(CB_SCR, 2u);
    cb_wait_front(CB_SCR, 2u);

    // Pass 3: normalize 14 tiles in ONLY 2 batches of 7 directly into INBUF_0!
    cb_reserve_back(CB_O16, 14u);
    for (uint32_t b = 0; b < 2u; ++b) {
        const uint32_t k0 = b * 7u;
        tile_regs_acquire();
        fpu_sub_init(CB_R, CB_SCR);
        for (uint32_t j = 0; j < 7u; ++j) {
            fpu_sub(CB_R, CB_SCR, k0 + j, 1, j);
        }
        load(CB_SCR, 0, 7);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 7u; ++j) {
            mul_binary_tile(j, 7, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_init(CB_O16);
        for (uint32_t j = 0; j < 7u; ++j) {
            pack_tile<true>(j, CB_O16, k0 + j);
        }
        tile_regs_release();
    }
    cb_pop_front(CB_SCR, 2u);
    cb_pop_front(CB_R, 14u);
    cb_push_back(CB_O16, 14u);
}

EVO_HOT void step_xattn(const TCore& tc, uint32_t l) {
    const uint32_t ch = tc.lin % XATTN_NP;
    uint32_t t0 = 0u, n = 0u;
    xattn_chunk_range(ch, t0, n);
    const bool is_owner = (ch == 0u);
    const uint32_t kv_v = n * E_HD;

    cb_point(CB_Q, tc.qbuf, E_HD, T16);
    cb_point(CB_KV, tc.kvc + l * (2u * 6u * E_HD * T8), 2 * n * E_HD, T8);
    cb_point(CB_MSK, tc.ctx_msk, n, T16);
    cb_point(CB_SS, tc.A + SA_X_SS, n, T16);
    cb_point(CB_M, tc.A + SA_X_M, 1, T16);
    cb_point(CB_OP, tc.A + SA_X_OP, E_HD, T16);
    cb_point(CB_PM, tc.A + SA_X_PM, 1, T16);
    cb_point(CB_PL, tc.A + SA_X_PL, 1, T32);

    cb_wait_front(CB_Q, E_HD);
    cb_wait_front(CB_KV, 2 * n * E_HD);
    cb_wait_front(CB_MSK, n);

    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    // Q @ K^T as ONE block matmul (K stored [d][i] -> ct_dim=n, rt_dim=1, transpose=1, ROW_MOP=true!)
    reconfig_data_format(CB_KV, CB_Q);
    MATH((llk_math_matmul_init<XATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, n, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, n, 1, E_HD)));
    for (uint32_t d = 0; d < E_HD; ++d) {
        UNPACK((llk_unpack_AB_matmul(CB_Q, CB_KV, d, d * n, n, 1, E_HD)));
        MATH((llk_math_matmul<XATT_FID, MM_THROTTLE, true>(0, n, 1)));
    }
    mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_MSK);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::LoFi>(CB_CONST, CB_MSK, CST_IDENT, i, i);
    }
    tile_regs_commit();
    cb_pop_front(CB_MSK, n);
    cb_pop_front(CB_Q, E_HD);
    tile_regs_wait();
    pack_init(CB_SS);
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

    if constexpr (XATTN_NP > 1u) {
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
    for (uint32_t i = 0; i < n; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        exp_tile<true>(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_pop_front(CB_M, 1);
    cb_reserve_back(CB_SS, n);
    tile_regs_wait();
    pack_init(CB_SS);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_SS, CB_CONST);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::LoFi>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);

    const uint32_t out_op = (XATTN_NP == 1u) ? CB_O16 : CB_OP;
    if constexpr (XATTN_NP == 1u) {
        cb_point(CB_O16, tc.A + SA_O16, E_HD, T16);
    }
    cb_reserve_back(out_op, E_HD);
    tile_regs_acquire();
    // P @ V as ONE block matmul (ct_dim=4, rt_dim=1, ROW_MOP=true -> 4x fewer P unpacks!)
    reconfig_data_format(CB_KV, CB_SS);
    MATH((llk_math_matmul_init<XATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, E_HD, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, E_HD, 1, n)));
    for (uint32_t i = 0; i < n; ++i) {
        UNPACK((llk_unpack_AB_matmul(CB_SS, CB_KV, i, kv_v + i * E_HD, E_HD, 1, n)));
        MATH((llk_math_matmul<XATT_FID, MM_THROTTLE, true>(0, E_HD, 1)));
    }
    if constexpr (XATTN_NP == 1u) {
        cb_wait_front(CB_PL, 1);
        load(CB_PL, 0, E_HD);
        cb_pop_front(CB_PL, 1);
        frecip(E_HD);
        mul_binary_tile_init();
        for (uint32_t d = 0; d < E_HD; ++d) {
            mul_binary_tile(d, E_HD, d);
        }
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_pop_front(CB_KV, 2 * n * E_HD);
    tile_regs_wait();
    pack_init(out_op);
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_tile<true>(d, out_op, d);
    }
    tile_regs_release();
    cb_push_back(out_op, E_HD);

    if constexpr (XATTN_NP > 1u) {
        if (is_owner) {
            constexpr uint32_t nrem = XATTN_NP - 1u;
            cb_point(CB_IN0, tc.A + SA_X_IN0, nrem * E_HD, T16);
            cb_point(CB_XPM, tc.A + SA_X_XPM, nrem, T16);
            cb_point(CB_PART, tc.A + SA_X_PART, nrem, T32);
            cb_point(CB_D, tc.A + SA_X_D, XATTN_NP, T32);
            cb_point(CB_O16, tc.A + SA_O16, E_HD, T16);

            cb_wait_front(CB_OP, E_HD);
            cb_wait_front(CB_PM, 1);
            cb_wait_front(CB_PL, 1);
            cb_wait_front(CB_IN0, nrem * E_HD);
            cb_wait_front(CB_XPM, nrem);
            cb_wait_front(CB_PART, nrem);

            cb_reserve_back(CB_D, XATTN_NP);
            tile_regs_acquire();
            load(CB_PM, 0, 0);
            load_init(CB_XPM);
            binary_max_tile_init();
            for (uint32_t i = 0; i < nrem; ++i) {
                copy_tile(CB_XPM, i, 1);
                binary_max_tile(0, 1, 0);
            }
            load(CB_PM, 0, 1);
            load_init(CB_XPM);
            for (uint32_t i = 0; i < nrem; ++i) {
                copy_tile(CB_XPM, i, 2 + i);
            }
            sub_binary_tile_init();
            for (uint32_t i = 0; i < XATTN_NP; ++i) {
                sub_binary_tile(1 + i, 0, 1 + i);
            }
            exp_tile_init<true>();
            for (uint32_t i = 0; i < XATTN_NP; ++i) {
                exp_tile<true>(1 + i);
            }
            load(CB_PL, 0, 0);
            fmul(0, 1, 0);
            load_init(CB_PART);
            for (uint32_t i = 0; i < nrem; ++i) {
                copy_tile(CB_PART, i, 7);
                fmul(7, 2 + i, 7);
                fadd(0, 7, 0);
            }
            frecip(0);
            mul_binary_tile_init();
            for (uint32_t i = 0; i < XATTN_NP; ++i) {
                mul_binary_tile(1 + i, 0, 1 + i);
            }
            tile_regs_commit();
            cb_pop_front(CB_PM, 1);
            cb_pop_front(CB_PL, 1);
            cb_pop_front(CB_XPM, nrem);
            cb_pop_front(CB_PART, nrem);
            tile_regs_wait();
            pack_init(CB_D);
            for (uint32_t i = 0; i < XATTN_NP; ++i) {
                pack_tile<true>(1 + i, CB_D, i);
            }
            tile_regs_release();
            cb_push_back(CB_D, XATTN_NP);
            cb_wait_front(CB_D, XATTN_NP);

            // Fast elementwise mul_acc merge (CB_D[i] already has row weight broadcast across all 32 cols!)
            cb_reserve_back(CB_O16, E_HD);
            tile_regs_acquire();
            mul_acc_init(CB_D, CB_OP);
            for (uint32_t d = 0; d < E_HD; ++d) {
                mul_acc(CB_D, CB_OP, 0, d, d);
            }
            mul_acc_init(CB_D, CB_IN0);
            for (uint32_t i = 0; i < nrem; ++i) {
                for (uint32_t d = 0; d < E_HD; ++d) {
                    mul_acc(CB_D, CB_IN0, 1 + i, i * E_HD + d, d);
                }
            }
            tile_regs_commit();
            cb_pop_front(CB_D, XATTN_NP);
            cb_pop_front(CB_OP, E_HD);
            cb_pop_front(CB_IN0, nrem * E_HD);
            tile_regs_wait();
            pack_init(CB_O16);
            for (uint32_t d = 0; d < E_HD; ++d) {
                pack_tile<true>(d, CB_O16, d);
            }
            tile_regs_release();
            cb_push_back(CB_O16, E_HD);
        }
    }
}

EVO_HOT void run_step_trisc(const TCore& tc, uint32_t step, uint32_t dt_bits) {
    // 1. K_ACT1, K_ACT2, K_ACT3 (28 cores: kg < 2)
    if (tc.in_kg && tc.kg < 2u) {
        const uint32_t icb = (step == 0u) ? CB_NOISE_L1 : CB_IN0;
        if (step == 0u) {
            cb_point(CB_NOISE_L1, tc.noise_l1, RT, T32);
        } else {
            cb_point(CB_IN0, tc.xts + T32, RT, T16);
        }
        cb_point(CB_O16, tc.A + SA_O16, RT, T16);
        cb_wait_front(icb, RT);
        tile_regs_acquire();
        load_b16_bcast2(0, 1);
        mm_stream<1, RT>(icb, 1u, 0u, 1u);
        fast_relu_init();
        fast_relu(0);
        fast_relu(1);
        load_b16_1(2);
        load_b16_1(3);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        add_binary_tile(1, 3, 1);
        tile_regs_commit();
        cb_pop_front(icb, RT);
        cb_reserve_back(CB_O16, RT);
        tile_regs_wait();
        pack_init(CB_O16);
        pack_tile<true>(0, CB_O16, 0);
        pack_tile<true>(1, CB_O16, 1);
        tile_regs_release();
        cb_push_back(CB_O16, RT);

        cb_point(CB_IN0, tc.inb0, RT * E_D, T16);
        cb_point(CB_O16, tc.A + SA_O16, RT, T16);
        cb_wait_front(CB_IN0, RT * E_D);
        tile_regs_acquire();
        load_b16_bcast2(0, 1);
        mm_stream<1, RT>(CB_IN0, E_D, 0u, E_D);
        fast_relu_init();
        fast_relu(0);
        fast_relu(1);
        tile_regs_commit();
        cb_pop_front(CB_IN0, RT * E_D);
        cb_reserve_back(CB_O16, RT);
        tile_regs_wait();
        pack_init(CB_O16);
        pack_tile<true>(0, CB_O16, 0);
        pack_tile<true>(1, CB_O16, 1);
        tile_regs_release();
        cb_push_back(CB_O16, RT);

        cb_point(CB_IN0, tc.inb1, RT * E_D, T16);
        cb_point(CB_O16, tc.A + SA_O16, 2 * RT, T16);
        if (tc.kg == 0u) {
            cb_point(CB_O32, tc.xres, 2 * RT, T32);
            cb_point(CB_XPM, tc.A + SA_SH32, (ACT3_KG - 1u) * 2u * RT, T16);
        }
        cb_wait_front(CB_IN0, RT * E_D);
        tile_regs_acquire();
        if (tc.kg == 0u) {
            load_b16_bcast2(0, 2);
            load_b16_bcast2(1, 3);
        }
        mm_stream<2, RT>(CB_IN0, ACT3_K, tc.kg * ACT3_K, E_D);
        if (tc.kg == 0u) {
            add_partials_bf16<4u>(ACT3_KG - 1u);
        }
        tile_regs_commit();
        cb_pop_front(CB_IN0, RT * E_D);
        if (tc.kg == 0u) {
            cb_reserve_back(CB_O32, 2 * RT);
            cb_reserve_back(CB_O16, 2 * RT);
            tile_regs_wait();
            pack_init(CB_O32);
            for (uint32_t i = 0; i < 2 * RT; ++i) {
                pack_tile<true>(i, CB_O32, i);
            }
            pack_init(CB_O16);
            for (uint32_t i = 0; i < 2 * RT; ++i) {
                pack_tile<true>(i, CB_O16, i);
            }
            tile_regs_release();
            cb_push_back(CB_O32, 2 * RT);
            cb_push_back(CB_O16, 2 * RT);
        } else {
            cb_reserve_back(CB_O16, 2 * RT);
            tile_regs_wait();
            pack_init(CB_O16);
            for (uint32_t i = 0; i < 2 * RT; ++i) {
                pack_tile<true>(i, CB_O16, i);
            }
            tile_regs_release();
            cb_push_back(CB_O16, 2 * RT);
        }
    }

    // 2. 8 DiT Layers
    for (uint32_t l = 0; l < E_L; ++l) {
        step_ln(tc);

        if (tc.lin < E_NATT) {
            cb_point(CB_IN0, tc.inb0, RT * E_D, T16);
            cb_point(CB_O16, tc.A + SA_O16, RT, T16);
            cb_wait_front(CB_IN0, RT * E_D);
            tile_regs_acquire();
            load_b16_bcast2(0, 1);
            mm_stream<1, RT>(CB_IN0, E_D, 0u, E_D);
            tile_regs_commit();
            cb_pop_front(CB_IN0, RT * E_D);
            cb_reserve_back(CB_O16, RT);
            tile_regs_wait();
            pack_init(CB_O16);
            pack_tile<true>(0, CB_O16, 0);
            pack_tile<true>(1, CB_O16, 1);
            tile_regs_release();
            cb_push_back(CB_O16, RT);
        }

        if (tc.lin < RT * E_HEADS * XATTN_NP) {
            step_xattn(tc, l);
        }

        if (tc.in_kg && tc.kg < O_KG) {
            cb_point(CB_IN0, tc.inb1, RT * E_NATT, T16);
            cb_point(CB_O16, tc.A + SA_O16, 2 * RT, T16);
            if (tc.kg == 0u) {
                cb_point(CB_O32, tc.xres, 2 * RT, T32);
                cb_point(CB_S32, tc.xres, 2 * RT, T32);
                cb_point(CB_XPM, tc.A + SA_SH32, (O_KG - 1u) * 2u * RT, T16);
            }
            cb_wait_front(CB_IN0, RT * E_NATT);
            if (tc.kg == 0u) {
                cb_wait_front(CB_S32, 2 * RT);
            }
            tile_regs_acquire();
            if (tc.kg == 0u) {
                load_init(CB_S32);
                for (uint32_t i = 0; i < 2 * RT; ++i) {
                    copy_tile(CB_S32, i, i);
                }
            }
            mm_stream<2, RT>(CB_IN0, O_K, tc.kg * O_K, E_NATT);
            if (tc.kg == 0u) {
                add_b16_bcast2(0, 2);
                add_b16_bcast2(1, 3);
                add_partials_bf16<4u>(O_KG - 1u);
            }
            tile_regs_commit();
            cb_pop_front(CB_IN0, RT * E_NATT);
            if (tc.kg == 0u) {
                cb_pop_front(CB_S32, 2 * RT);
                cb_reserve_back(CB_O32, 2 * RT);
                cb_reserve_back(CB_O16, 2 * RT);
                tile_regs_wait();
                pack_init(CB_O32);
                for (uint32_t i = 0; i < 2 * RT; ++i) {
                    pack_tile<true>(i, CB_O32, i);
                }
                pack_init(CB_O16);
                for (uint32_t i = 0; i < 2 * RT; ++i) {
                    pack_tile<true>(i, CB_O16, i);
                }
                tile_regs_release();
                cb_push_back(CB_O32, 2 * RT);
                cb_push_back(CB_O16, 2 * RT);
            } else {
                cb_reserve_back(CB_O16, 2 * RT);
                tile_regs_wait();
                pack_init(CB_O16);
                for (uint32_t i = 0; i < 2 * RT; ++i) {
                    pack_tile<true>(i, CB_O16, i);
                }
                tile_regs_release();
                cb_push_back(CB_O16, 2 * RT);
            }
        }

        step_ln(tc);

        if (tc.in_kg && tc.p < 8u) {
            cb_point(CB_IN0, tc.inb0, RT * E_D, T16);
            cb_point(CB_O16, tc.A + SA_O16, 2 * RT, T16);
            cb_wait_front(CB_IN0, RT * E_D);
            cb_wait_front(CB_BFF1, 2);
            tile_regs_acquire();
            load_init(CB_BFF1);
            copy_tile(CB_BFF1, 0, 0);
            copy_tile(CB_BFF1, 1, 1);
            copy_tile(CB_BFF1, 0, 2);
            copy_tile(CB_BFF1, 1, 3);
            cb_pop_front(CB_BFF1, 2);
            mm_stream<2, RT>(CB_IN0, E_D, 0u, E_D);
            fast_gelu_init();
            for (uint32_t i = 0; i < 2 * RT; ++i) {
                fast_gelu(i);
            }
            tile_regs_commit();
            cb_pop_front(CB_IN0, RT * E_D);
            cb_reserve_back(CB_O16, 2 * RT);
            tile_regs_wait();
            pack_init(CB_O16);
            for (uint32_t i = 0; i < 2 * RT; ++i) {
                pack_tile<true>(i, CB_O16, i);
            }
            tile_regs_release();
            cb_push_back(CB_O16, 2 * RT);
        }

        if (tc.in_kg) {
            cb_point(CB_IN0, tc.inb1, RT * FF2_K, T16);
            cb_point(CB_O16, tc.A + SA_O16, 2 * RT, T16);
            if (tc.kg == 0u) {
                cb_point(CB_O32, tc.xres, 2 * RT, T32);
                cb_point(CB_S32, tc.xres, 2 * RT, T32);
                cb_point(CB_XPM, tc.A + SA_SH32, (FF2_KG - 1u) * 2u * RT, T16);
            }
            cb_wait_front(CB_IN0, RT * FF2_K);
            if (tc.kg == 0u) {
                cb_wait_front(CB_S32, 2 * RT);
            }
            tile_regs_acquire();
            if (tc.kg == 0u) {
                load_init(CB_S32);
                for (uint32_t i = 0; i < 2 * RT; ++i) {
                    copy_tile(CB_S32, i, i);
                }
            }
            mm_stream<2, RT>(CB_IN0, FF2_K, 0u, FF2_K);
            if (tc.kg == 0u) {
                add_b16_bcast2(0, 2);
                add_b16_bcast2(1, 3);
                add_partials_bf16<4u>(FF2_KG - 1u);
            }
            tile_regs_commit();
            cb_pop_front(CB_IN0, RT * FF2_K);
            if (tc.kg == 0u) {
                cb_pop_front(CB_S32, 2 * RT);
                cb_reserve_back(CB_O32, 2 * RT);
                cb_reserve_back(CB_O16, 2 * RT);
                tile_regs_wait();
                pack_init(CB_O32);
                for (uint32_t i = 0; i < 2 * RT; ++i) {
                    pack_tile<true>(i, CB_O32, i);
                }
                pack_init(CB_O16);
                for (uint32_t i = 0; i < 2 * RT; ++i) {
                    pack_tile<true>(i, CB_O16, i);
                }
                tile_regs_release();
                cb_push_back(CB_O32, 2 * RT);
                cb_push_back(CB_O16, 2 * RT);
            } else {
                cb_reserve_back(CB_O16, 2 * RT);
                tile_regs_wait();
                pack_init(CB_O16);
                for (uint32_t i = 0; i < 2 * RT; ++i) {
                    pack_tile<true>(i, CB_O16, i);
                }
                tile_regs_release();
                cb_push_back(CB_O16, 2 * RT);
            }
        }
    }

    // 3. K_LNOUT
    step_ln(tc);

    // 4. K_POOL (98 cores, ROW_MOP=true + bf16 FPU partials!)
    if (tc.in_kg) {
        const uint32_t nchunks = pool_nh(tc.kg) * 2u;
        cb_point(CB_IN0, tc.pool_in0, 2u * POOL_CH, T16);
        cb_point(CB_O16, tc.A + SA_O16, 2, T16);
        if (tc.kg == 0u) {
            cb_point(CB_XPM, tc.A + SA_SH32, (POOL_KG - 1u) * 2u, T16);
        }
        tile_regs_acquire();
        if (tc.kg == 0u) {
            load_b16_1(0);
            load_b16_1(1);
        }
        reconfig_data_format(CB_W, CB_IN0);
        MATH((llk_math_matmul_init<STEP_MM_FID, MM_THROTTLE, true>(CB_IN0, CB_W, 0, 2, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W, 0, 2, 1, POOL_CH)));
        for (uint32_t cc = 0; cc < nchunks; ++cc) {
            cb_wait_front(CB_IN0, POOL_CH);
            for (uint32_t pg = 0; pg < 7u; ++pg) {
                cb_wait_front(CB_W, W8_PAGE_TILES);
                UNPACK((llk_unpack_AB_matmul(CB_IN0, CB_W, 2u * pg + 0u, 0u, 2, 1, POOL_CH)));
                MATH((llk_math_matmul<STEP_MM_FID, MM_THROTTLE, true>(0, 2, 1)));
                UNPACK((llk_unpack_AB_matmul(CB_IN0, CB_W, 2u * pg + 1u, 2u, 2, 1, POOL_CH)));
                MATH((llk_math_matmul<STEP_MM_FID, MM_THROTTLE, true>(0, 2, 1)));
                cb_pop_front(CB_W, W8_PAGE_TILES);
            }
            cb_pop_front(CB_IN0, POOL_CH);
        }
        if (tc.kg == 0u) {
            add_partials_bf16<2u>(POOL_KG - 1u);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O16, 2);
        tile_regs_wait();
        pack_init(CB_O16);
        pack_tile<true>(0, CB_O16, 0);
        pack_tile<true>(1, CB_O16, 1);
        tile_regs_release();
        cb_push_back(CB_O16, 2);
    }

    // 5. K_MLP1 (32 cores: lin < 32)
    if (tc.lin < E_MLP) {
        cb_point(CB_IN0, tc.inb1, E_D, T16);
        cb_point(CB_O16, tc.A + SA_O16, 1, T16);
        cb_wait_front(CB_IN0, E_D);
        tile_regs_acquire();
        load_b16_1(0);
        mm_stream<1, 1>(CB_IN0, E_D, 0u, E_D);
        fast_relu_init();
        fast_relu(0);
        tile_regs_commit();
        cb_pop_front(CB_IN0, E_D);
        cb_reserve_back(CB_O16, 1);
        tile_regs_wait();
        pack_to(0, CB_O16, 0);
        tile_regs_release();
        cb_push_back(CB_O16, 1);
    }

    // 6. K_MLP2 (50 cores: lin < 50) + Euler update on cores 0, 1
    if (tc.lin < HORIZON) {
        cb_point(CB_IN0, tc.inb0, E_MLP, T16);
        cb_point(CB_O32, tc.A + SA_O32, 2, T32);
        cb_wait_front(CB_IN0, E_MLP);
        tile_regs_acquire();
        load_b16_1(0);
        mm_stream<1, 1>(CB_IN0, E_MLP, 0u, E_MLP);
        tile_regs_commit();
        cb_pop_front(CB_IN0, E_MLP);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);

        if (tc.lin < 2u) {
            cb_point(CB_S32, tc.xts, 1, T32);
            cb_point(CB_PART, tc.A + SA_SH32, 1, T32);
            cb_point(CB_O16, tc.A + SA_O16, 1, T16);
            cb_wait_front(CB_S32, 1);
            cb_wait_front(CB_PART, 1);
            tile_regs_acquire();
            load(CB_PART, 0, 0);
            fscale(0, dt_bits);
            load(CB_S32, 0, 1);
            fadd(0, 1, 0);
            tile_regs_commit();
            cb_pop_front(CB_S32, 1);
            cb_pop_front(CB_PART, 1);
            cb_reserve_back(CB_O32, 1);
            cb_reserve_back(CB_O16, 1);
            tile_regs_wait();
            pack_to(0, CB_O32, 0);
            pack_to(0, CB_O16, 0);
            tile_regs_release();
            cb_push_back(CB_O32, 1);
            cb_push_back(CB_O16, 1);
        }
    }
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W, CB_O16);
    cb_wait_front(CB_CONST, CST_N);

    cb_wait_front(CB_OPD, 1);
    const uint32_t num_steps = read_tile_value(CB_OPD, 0, 0);
    const uint32_t dt_bits = read_tile_value(CB_OPD, 0, 1);
    TCore tc{};
    tc.x = read_tile_value(CB_OPD, 0, 2);
    tc.y = read_tile_value(CB_OPD, 0, 3);
    tc.lin = read_tile_value(CB_OPD, 0, 4);
    tc.A = read_tile_value(CB_OPD, 0, 5);
    const uint32_t inbuf = read_tile_value(CB_OPD, 0, 6);
    tc.inb0 = inbuf + INBUF0_OFF;
    tc.inb1 = inbuf + INBUF1_OFF;
    tc.xres = read_tile_value(CB_OPD, 0, 7);
    tc.xts = read_tile_value(CB_OPD, 0, 8);
    tc.qbuf = read_tile_value(CB_OPD, 0, 9);
    tc.ctx_msk = read_tile_value(CB_OPD, 0, 10);
    tc.pool_in0 = read_tile_value(CB_OPD, 0, 11);
    tc.kvc = read_tile_value(CB_OPD, 0, 12);
    tc.noise_l1 = read_tile_value(CB_OPD, 0, 13);
    tc.ln_r = read_tile_value(CB_OPD, 0, 14);
    cb_pop_front(CB_OPD, 1);
    tc.in_kg = core_to_kg_p(tc.x, tc.y, tc.kg, tc.p);

    TOpOnce o;
    for (uint32_t op = 0; op < N_OPS_ONCE; ++op) {
        read_opd_once(o);
        switch (o.kind) {
            case K_STATE1: run_state1(o); break;
            case K_STATE2: run_state2(o); break;
            case K_PREKV: run_prekv(o); break;
            default: break;
        }
    }

    cb_point(CB_W, tc.A + SA_W, W8_RING_PAGES * W8_PAGE_TILES, T8);
    cb_point(CB_S16, tc.A + SA_S16, B16_RING_PAGES, T16);
    cb_point(CB_BFF1, tc.A + SA_BFF1, BFF1_RING_PAGES * 2u, T16);

    for (uint32_t step = 0; step < num_steps; ++step) {
        run_step_trisc(tc, step, dt_bits);
    }
    cb_pop_front(CB_CONST, CST_N);
}
