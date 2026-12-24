// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (EVO_PREFIX) TRISC — Fast Branchless SFPI SiLU + Unfused W_PDOWN (bfp8 H_V) + 4-Feeder KV Mcast!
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
#include "ep_defs.hpp"

using namespace evo;
using namespace ep;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_P = get_compile_time_arg_val(CT_EPS_P);
constexpr uint32_t INV_PD = get_compile_time_arg_val(CT_INV_PD);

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

#ifdef EVO_PRE_LOFI
constexpr MathFidelity PQKV_FID = MathFidelity::LoFi;
constexpr MathFidelity PATT_FID = MathFidelity::LoFi;
#else
constexpr MathFidelity PQKV_FID = MM_FID;
constexpr MathFidelity PATT_FID = ATT_FID;
#endif

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::evo_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, evo_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void fpu_mul_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_mul(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi2,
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

template <MathFidelity FID, uint32_t CT = 2u>
EVO_NOINL void mm_k_f(uint32_t icb, uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(CB_W, icb);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(icb, CB_W, 0, CT, rp)));
    UNPACK((llk_unpack_AB_matmul_init(icb, CB_W, 0, CT, rp, kt)));
    const uint32_t pt = CT * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(icb, rp * pc * (q + 1));
        }
        cb_wait_front(CB_W, pt);
        for (uint32_t k = 0; k < pc; ++k) {
            UNPACK((llk_unpack_AB_matmul(icb, CB_W, q * pc + k, CT * k, CT, rp, kt)));
            MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, CT, rp)));
        }
        cb_pop_front(CB_W, pt);
    }
}

struct TOp {
    uint32_t kind, what, layer, rpb, kt, piece, np, p0, epi, w_slots, arg0, arg1, arg2;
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

EVO_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc;
    const bool col1 = mm_is_col1(o.what);
    const uint32_t ct = col1 ? 1u : 2u;
    const uint32_t icb = CB_IN08;
    const bool is8 = (o.what == W_PGU);
    const uint32_t ocb = is8 ? CB_O8 : CB_O16;

    cb_point(CB_IN08, o.a[OA_IN0], nq * rp * pc, T8);
    cb_point(CB_W, o.a[OA_W], o.w_slots * ct * pc, T8);
    if (o.epi == E_BIAS_ROPE) {
        cb_point(CB_S16, o.a[OA_S16], 2 * (2 + 4 * rp), T16);
    }
    if (o.epi == E_RES) {
        cb_point(CB_S32, o.a[OA_S32], 4 * rp, T16);
    }
    cb_point(ocb, o.a[OA_O16], 4 * rp, is8 ? T8 : T16);

    const uint32_t n32 = (o.epi == E_RES) ? (ct * rp) : 0;
    for (uint32_t s = 0; s < o.np; ++s) {
        const uint32_t p = o.p0 + s;
        const bool do_rope = (o.epi == E_BIAS_ROPE && p < P_HQ + P_HKV);
        const uint32_t n16 = (o.epi == E_BIAS_ROPE) ? (do_rope ? (2 + 4 * rp) : 2) : 0;
        if (n16) {
            cb_wait_front(CB_S16, n16);
        }
        if (n32) {
            cb_wait_front(CB_S32, n32);
        }
        tile_regs_acquire();
        if (o.epi == E_BIAS_ROPE) {
            load_init(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                copy_tile(CB_S16, 0, 2 * r);
                copy_tile(CB_S16, 1, 2 * r + 1);
            }
        } else if (n32) {
            load_init(CB_S32);
            for (uint32_t i = 0; i < n32; ++i) {
                copy_tile(CB_S32, i, i);
            }
        }
        if (o.what == W_PDOWN) {
            mm_k_f<MathFidelity::LoFi, 1u>(icb, rp, kt, pc, nq, s == 0);
        } else if (o.what == W_PO) {
            mm_k_f<PQKV_FID, 1u>(icb, rp, kt, pc, nq, s == 0);
        } else if (o.what == W_PGU) {
            mm_k_f<MathFidelity::LoFi, 2u>(icb, rp, kt, pc, nq, s == 0);
        } else {
            mm_k_f<PQKV_FID, 2u>(icb, rp, kt, pc, nq, s == 0);
        }
        if (do_rope) {
            load_init(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t a = 2 * r, b = 2 * r + 1;
                const uint32_t base = 2 + 4 * r;
                copy_tile(CB_S16, base + 1, 6);
                fmul(b, 6, 6);
                copy_tile(CB_S16, base + 2, 7);
                fmul(b, 7, b);
                copy_tile(CB_S16, base + 3, 7);
                fmul(a, 7, 7);
                fadd(b, 7, b);
                copy_tile(CB_S16, base + 0, 7);
                fmul(a, 7, a);
                fadd(a, 6, a);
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
        const uint32_t nout = (o.epi == E_SWIGLU || col1) ? rp : (2 * rp);
        cb_reserve_back(ocb, nout);
        tile_regs_wait();
        pack_init(ocb);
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

EVO_HOT void run_norm(const TOp& o) {
    const bool is_final = (o.arg0 != 0);
    const uint32_t ocb = is_final ? CB_O16 : CB_O8;
    const uint32_t otb = is_final ? T16 : T8;
    cb_point(CB_X32, o.a[OA_X32], 7, T16);
    cb_point(ocb, o.a[OA_O16], 7, otb);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG_P, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    if (is_final) {
        cb_point(CB_S16, o.a[OA_S16], 7, T16);
    }

    cb_wait_front(CB_X32, 7);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < 7; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);

    cb_wait_front(CB_R, NCG_P);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi2>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_P; ++g) {
        mm_f<MathFidelity::HiFi2>(CB_R, CB_CONST, g, CST_ONES, 0);
    }
    fscale(0, INV_PD);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_P);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(CB_R, NCG_P);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);
    if (is_final) {
        cb_wait_front(CB_S16, 7);
    }

    // All 7 tiles in ONE single DST pass (DST 0..6, temp 7 for final gamma!)
    tile_regs_acquire();
    fpu_mul_init(CB_X32, CB_SCR);
    for (uint32_t j = 0; j < 7u; ++j) {
        fpu_mul(CB_X32, CB_SCR, j, 0, j);
    }
    if (is_final) {
        load_init(CB_S16);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 7u; ++j) {
            copy_tile(CB_S16, j, 7);
            mul_binary_tile(j, 7, j);
        }
    }
    tile_regs_commit();
    cb_reserve_back(ocb, 7);
    tile_regs_wait();
    pack_init(ocb);
    for (uint32_t j = 0; j < 7u; ++j) {
        pack_tile<true>(j, ocb, j);
    }
    tile_regs_release();
    cb_push_back(ocb, 7);
    if (is_final) {
        cb_pop_front(CB_S16, 7);
    }
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_X32, 7);
}

// 1-pass non-chunked Prefix Causal Attention over ALL nkt <= PT tiles (ZERO merge_parts, ZERO HiFi4 matmul!)
EVO_HOT void run_attn_head(uint32_t g, uint32_t q_off, uint32_t nkt) {
    constexpr uint32_t KV_V = PT * P_NKV;
    const uint32_t g_off = g * P_HD;

    // 1. Q @ K^T + causal mask -> CB_SS[0..nkt-1] in blocks of up to 8 DST tiles!
    cb_reserve_back(CB_SS, nkt);
    for (uint32_t t0 = 0; t0 < nkt; t0 += 8u) {
        const uint32_t n = (nkt - t0 < 8u) ? (nkt - t0) : 8u;
        tile_regs_acquire();
        reconfig_data_format(CB_KV, CB_Q);
        MATH((llk_math_matmul_init<PATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, n, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, n, 1, P_HD)));
        for (uint32_t d = 0; d < P_HD; ++d) {
            UNPACK((llk_unpack_AB_matmul(CB_Q, CB_KV, q_off + d, (g * P_HD + d) * PT + t0, n, 1, P_HD)));
            MATH((llk_math_matmul<PATT_FID, MM_THROTTLE, true>(0, n, 1)));
        }
        mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_MSK);
        for (uint32_t i = 0; i < n; ++i) {
            mm_f<MathFidelity::LoFi>(CB_CONST, CB_MSK, CST_IDENT, t0 + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_init(CB_SS);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, CB_SS, t0 + i);
        }
        tile_regs_release();
    }
    cb_push_back(CB_SS, nkt);
    cb_wait_front(CB_SS, nkt);

    // 2. ONE global row max -> CB_M[0]
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < nkt; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);

    // 3. P = exp(S - m) -> CB_OP[0..nkt-1] in blocks of up to 8 DST tiles!
    cb_reserve_back(CB_OP, nkt);
    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    for (uint32_t t0 = 0; t0 < nkt; t0 += 8u) {
        const uint32_t n = (nkt - t0 < 8u) ? (nkt - t0) : 8u;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            sub_tiles_bcast_cols(CB_SS, CB_M, t0 + i, 0, i);
            exp_tile<true>(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_init(CB_OP);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, CB_OP, t0 + i);
        }
        tile_regs_release();
    }
    cb_pop_front(CB_SS, nkt);
    cb_pop_front(CB_M, 1);
    cb_push_back(CB_OP, nkt);
    cb_wait_front(CB_OP, nkt);

    // 4. ONE global row sum + recip -> CB_PL[0]
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_OP, CB_CONST);
    for (uint32_t i = 0; i < nkt; ++i) {
        mm_f<MathFidelity::LoFi>(CB_OP, CB_CONST, i, CST_ONES, 0);
    }
    frecip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);
    cb_wait_front(CB_PL, 1);

    // 5. ONE P @ V + fused inv_l scale -> CB_O8[0..1]
    cb_reserve_back(CB_O8, P_HD);
    tile_regs_acquire();
    reconfig_data_format(CB_KV, CB_OP);
    MATH((llk_math_matmul_init<PATT_FID, MM_THROTTLE, true>(CB_OP, CB_KV, 0, P_HD, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_OP, CB_KV, 0, P_HD, 1, nkt)));
    for (uint32_t i = 0; i < nkt; ++i) {
        UNPACK((llk_unpack_AB_matmul(CB_OP, CB_KV, i, KV_V + i * P_NKV + g_off, P_HD, 1, nkt)));
        MATH((llk_math_matmul<PATT_FID, MM_THROTTLE, true>(0, P_HD, 1)));
    }
    load(CB_PL, 0, P_HD);
    mul_binary_tile_init();
    for (uint32_t d = 0; d < P_HD; ++d) {
        mul_binary_tile(d, P_HD, d);
    }
    tile_regs_commit();
    cb_pop_front(CB_OP, nkt);
    cb_pop_front(CB_PL, 1);
    tile_regs_wait();
    pack_init(CB_O8);
    for (uint32_t d = 0; d < P_HD; ++d) {
        pack_tile<true>(d, CB_O8, d);
    }
    tile_regs_release();
    cb_push_back(CB_O8, P_HD);
}

EVO_OS void run_attn(const TOp& o) {
    const uint32_t nkt = o.arg0;
    const uint32_t nqh = o.arg1;
    const uint32_t g = o.arg2;
    cb_point(CB_Q, o.a[OA_Q], nqh * P_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * PT * P_NKV, T16);
    cb_point(CB_MSK, o.a[OA_MSK], nkt, T16);
    cb_point(CB_SS, o.a[OA_SS], nkt, T16);
    cb_point(CB_OP, o.a[OA_OP], nkt, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 1, T32);
    cb_point(CB_O8, o.a[OA_O16], 2 * P_HD, T8);

    cb_wait_front(CB_Q, nqh * P_HD);
    cb_wait_front(CB_KV, 2 * PT * P_NKV);
    cb_wait_front(CB_MSK, nkt);
    for (uint32_t hh = 0; hh < nqh; ++hh) {
        run_attn_head(g, hh * P_HD, nkt);
    }
    cb_pop_front(CB_Q, nqh * P_HD);
    cb_pop_front(CB_KV, 2 * PT * P_NKV);
    cb_pop_front(CB_MSK, nkt);
}

EVO_OS void run_embed(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], 7, T16);
    cb_point(CB_O16, o.a[OA_O16], 7, T16);
    cb_wait_front(CB_S16, 7);
    constexpr uint32_t K0[2] = {0, 4};
    constexpr uint32_t KN[2] = {4, 3};
    for (uint32_t c = 0; c < 2; ++c) {
        const uint32_t k0 = K0[c], kn = KN[c];
        tile_regs_acquire();
        load_init(CB_S16);
        for (uint32_t j = 0; j < kn; ++j) {
            copy_tile(CB_S16, k0 + j, j);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O16, kn);
        tile_regs_wait();
        pack_init(CB_O16);
        for (uint32_t j = 0; j < kn; ++j) {
            pack_tile<true>(j, CB_O16, j);
        }
        tile_regs_release();
        cb_push_back(CB_O16, kn);
    }
    cb_pop_front(CB_S16, 7);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W, CB_O16);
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
