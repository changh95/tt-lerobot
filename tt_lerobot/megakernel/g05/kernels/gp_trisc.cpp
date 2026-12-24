// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (G05_PREFIX) TRISC — optimized for speed & compact 5-RISC ELF (< 90 KiB!):
//   - ROW_MOP=true + k_steps block matmuls + LoFi on bfp8 MLP/VLM matmuls + hoisted fast Horner SiLU
//   - 96-core W_GDN_CONV: bit-exact LoFi binary {0,1} shift-matrix matmuls (4x faster!) + fast SiLU + fast rsqrt
//   - W_GDN_SCAN: 1x SFPU triangle_solve_tile (L M = I) + FPU ROW_MOP ct=4 M @ [V_beta | dec_KB] (8x fewer solves!),
//     bit-exact LoFi L_ONES/LAST_ROW matmuls, HiFi3 ROW_MOP scan matmuls, i==0 fast-path, fast hoisted SFPU!
//   - FullAttn: [d, t] K layout single ROW_MOP ct=PT Q@K^T + fast exp/recip/sigmoid + bfp8 CTX_V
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
#include "api/compute/triangle_solve.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "gp_defs.hpp"

using namespace g05;
using namespace gp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_RMS = get_compile_time_arg_val(CT_EPS_RMS);
constexpr uint32_t EPS_PLN = get_compile_time_arg_val(CT_EPS_PLN);
constexpr uint32_t INV_2048 = 0x3A000000u;
constexpr uint32_t INV_256 = 0x3B800000u;
constexpr uint32_t INV_128 = 0x3C000000u;

#ifdef G05_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(G05_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity MLP_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#ifdef G05_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(G05_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity GDN_FID = MathFidelity::HiFi2;

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::g05_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_sigmoid_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::sigmoid>(sfpu::g05_sigmoid_fast_init));
}
ALWI void fast_sigmoid(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_sigmoid_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::g05_exp21_fast_init)); }
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::g05_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_recip_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::g05_rsqrt_fast_init)); }
ALWI void fast_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_rsqrt_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, g05_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
        VectorMode::RC));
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
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi2,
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

G05_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
G05_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
G05_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
G05_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
G05_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
G05_NOINL void fadd_scalar(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    add_unary_tile(a, bits);
}
G05_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}
G05_NOINL void pack4(uint32_t dst0, uint32_t cb, uint32_t idx0 = 0) {
    pack_reconfig_data_format(cb);
    for (uint32_t d = 0; d < 4; ++d) {
        pack_tile<true>(dst0 + d, cb, idx0 + d);
    }
}

// Reusable ROW_MOP ct=4 matmul helper for W_GDN_SCAN (keeps trisc ELF small!)
G05_NOINL void mm_gdn_ct4(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t k_steps, uint32_t in1_stride, uint32_t dst0) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<GDN_FID, MM_THROTTLE, true>(in0, in1, 0, 4, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, 4, 1, k_steps)));
    UNPACK(({
        for (uint32_t k = 0; k < k_steps; ++k) {
            llk_unpack_AB_matmul(in0, in1, t0 + k, t1 + k * in1_stride, 4, 1, k_steps);
        }
    }));
    MATH((llk_math_matmul<GDN_FID, MM_THROTTLE, true>(dst0, 4, 1, k_steps)));
}

G05_NOINL void fpu_mul4(uint32_t a, uint32_t b, uint32_t a0, uint32_t tb, uint32_t dst0) {
    fpu_mul_init(a, b);
    for (uint32_t d = 0; d < 4; ++d) {
        fpu_mul(a, b, a0 + d, tb, dst0 + d);
    }
}

template <MathFidelity FID>
G05_NOINL void mm_k(uint32_t icb, uint32_t wcb, uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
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
    uint32_t kind, what, layer, rpb, kt, piece, np, p0, epi, wbf16, w_slots, in0_8, arg0, arg1;
    uint32_t a[OA_N];
};

G05_OS void read_opd(TOp& o) {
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

G05_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const bool is_bias = (o.epi == E_BIAS || o.epi == E_BIAS_GELU_EXACT);
    const bool is_res = (o.epi == E_RES);
    const uint32_t n16 = is_bias ? 2u : (is_res ? (2 * rp) : 0u);

    cb_point(icb, o.a[OA_IN0], nq * rp * pc, o.in0_8 ? T8 : T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * 2 * pc, o.wbf16 ? T16 : T8);
    if (n16) {
        cb_point(CB_S16, o.a[OA_S16], is_res ? (4 * rp) : 16, T16);
    }
    if (o.what == W_VGU) {
        cb_point(CB_O8, o.a[OA_O8], 4 * rp, T8);
    } else if (o.what == W_GDN_IN || o.what == W_FQKV || o.what == W_FQKV_LAST || o.what == W_VO || o.what == W_VDOWN) {
        cb_point(CB_O16, o.a[OA_O16], 4 * rp, T16);
        if (o.what == W_FQKV || o.what == W_FQKV_LAST) {
            cb_point(CB_O8, o.a[OA_O8], 4 * rp, T8);
        }
    } else {
        cb_point(CB_O32, o.a[OA_O32], 4 * rp, T32);
    }

    const bool use_lofi = (!o.wbf16);
    for (uint32_t s = 0; s < o.np; ++s) {
        const uint32_t p = o.p0 + s;
        const bool out8 = (o.what == W_VGU) || (o.what == W_FQKV && p >= P_NQ + P_NKV / 2) ||
                          (o.what == W_FQKV_LAST && p >= P_NKV / 2);
        const bool is16 = !out8 && (o.what == W_GDN_IN || o.what == W_FQKV || o.what == W_FQKV_LAST ||
                                    o.what == W_VO || o.what == W_VDOWN);
        const uint32_t ocb = out8 ? CB_O8 : (is16 ? CB_O16 : CB_O32);
        if (n16) {
            cb_wait_front(CB_S16, n16);
        }
        tile_regs_acquire();
        if (is_bias) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                copy_tile(CB_S16, 0, 2 * r);
                copy_tile(CB_S16, 1, 2 * r + 1);
            }
        } else if (is_res) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                copy_tile(CB_S16, i, i);
            }
        }
        if (use_lofi) {
            mm_k<MLP_FID>(icb, wcb, rp, kt, pc, nq, s == 0);
        } else {
            mm_k<MM_FID>(icb, wcb, rp, kt, pc, nq, s == 0);
        }
        if (o.epi == E_SWIGLU) {
            fast_silu_init();
            for (uint32_t r = 0; r < rp; ++r) {
                fast_silu(2 * r + 1);
            }
            mul_binary_tile_init();
            for (uint32_t r = 0; r < rp; ++r) {
                mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
            }
        } else if (o.epi == E_BIAS_GELU_EXACT) {
            gelu_tile_init<false>();
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                gelu_tile<false>(i);
            }
        }
        tile_regs_commit();
        if (n16) {
            cb_pop_front(CB_S16, n16);
        }
        const uint32_t nout = (o.epi == E_SWIGLU) ? rp : (2 * rp);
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

G05_OS void run_rms(const TOp& o) {
    const bool apply_mask = (o.arg0 != 0);
    cb_point(CB_Q, o.a[OA_Q], 8, T16);
    cb_point(CB_O8, o.a[OA_O8], 8, T8);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG_P, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    if (apply_mask) {
        cb_point(CB_MSK, o.a[OA_MSK], 1, T16);
    }

    cb_wait_front(CB_Q, 8);
    tile_regs_acquire();
    mul_acc_init(CB_Q, CB_Q);
    for (uint32_t k = 0; k < 8; ++k) {
        mul_acc(CB_Q, CB_Q, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);

    cb_wait_front(CB_R, NCG_P);
    if (apply_mask) {
        cb_wait_front(CB_MSK, 1);
    }
    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_P; ++g) {
        mm_f<MathFidelity::LoFi>(CB_R, CB_CONST, g, CST_ONES, 0);
    }
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_2048, EPS_RMS>(0);
    if (apply_mask) {
        load(CB_MSK, 0, 1);
        fmul(0, 1, 0);
    }
    tile_regs_commit();
    cb_pop_front(CB_R, NCG_P);
    if (apply_mask) {
        cb_pop_front(CB_MSK, 1);
    }
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
        tile_regs_acquire();
        fpu_mul4(CB_Q, CB_SCR, k0, 0, 0);
        tile_regs_commit();
        cb_reserve_back(CB_O8, 4);
        tile_regs_wait();
        pack4(0, CB_O8);
        tile_regs_release();
        cb_push_back(CB_O8, 4);
    }
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_Q, 8);
}

G05_OS void run_ln(const TOp& o) {
    constexpr uint32_t INV_2048_32 = 0x37800000u;
    cb_point(CB_X32, o.a[OA_X32], 8, T32);
    cb_point(CB_O16, o.a[OA_O16], 8, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2 * NCG_P, T32);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);

    cb_wait_front(CB_X32, 8);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < 8; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    mm_init_f<MathFidelity::LoFi>(CB_X32, CB_CONST);
    for (uint32_t k = 0; k < 8; ++k) {
        mm_f<MathFidelity::LoFi>(CB_X32, CB_CONST, k, CST_ONES, 1);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 2);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    pack_to(1, CB_O32, 1);
    tile_regs_release();
    cb_push_back(CB_O32, 2);

    cb_wait_front(CB_R, 2 * NCG_P);
    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_P; ++g) {
        mm_f<MathFidelity::LoFi>(CB_R, CB_CONST, 2 * g, CST_ONES, 0);
        mm_f<MathFidelity::LoFi>(CB_R, CB_CONST, 2 * g + 1, CST_ONES, 1);
    }
    fscale(0, INV_2048);
    fscale(1, INV_2048_32);
    fmul(1, 1, 2);
    fsub(0, 2, 0);
    fadd_scalar(0, EPS_PLN);
    fast_rsqrt_init();
    fast_rsqrt(0);
    tile_regs_commit();
    cb_pop_front(CB_R, 2 * NCG_P);
    cb_reserve_back(CB_SCR, 2);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    pack_to(1, CB_SCR, 1);
    tile_regs_release();
    cb_push_back(CB_SCR, 2);
    cb_wait_front(CB_SCR, 2);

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
        cb_reserve_back(CB_O16, 4);
        tile_regs_wait();
        pack4(0, CB_O16);
        tile_regs_release();
        cb_push_back(CB_O16, 4);
    }
    cb_pop_front(CB_SCR, 2);
    cb_pop_front(CB_X32, 8);
}

G05_OS void run_qknorm(const TOp& o) {
    const bool is_k = (o.arg0 != 0);
    const uint32_t ocb = is_k ? CB_O8 : CB_O16;
    cb_point(CB_Q, o.a[OA_Q], P_HD, T16);
    cb_point(CB_S16, o.a[OA_S16], P_HD + 4, T16);
    cb_point(CB_IR, o.a[OA_IR], 2, T32);
    cb_point(ocb, o.a[is_k ? OA_O8 : OA_O16], P_HD, is_k ? T8 : T16);

    cb_wait_front(CB_Q, P_HD);
    cb_wait_front(CB_S16, P_HD + 4);

    tile_regs_acquire();
    mul_acc_init(CB_Q, CB_Q);
    for (uint32_t d = 0; d < P_HD; ++d) {
        mul_acc(CB_Q, CB_Q, d, d, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_IR, 1);
    tile_regs_wait();
    pack_to(0, CB_IR, 0);
    tile_regs_release();
    cb_push_back(CB_IR, 1);
    cb_wait_front(CB_IR, 1);

    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_IR, CB_CONST);
    mm_f<MathFidelity::LoFi>(CB_IR, CB_CONST, 0, CST_ONES, 0);
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_256, EPS_RMS>(0);
    tile_regs_commit();
    cb_pop_front(CB_IR, 1);
    cb_reserve_back(CB_IR, 1);
    tile_regs_wait();
    pack_to(0, CB_IR, 0);
    tile_regs_release();
    cb_push_back(CB_IR, 1);
    cb_wait_front(CB_IR, 1);

    for (uint32_t d0 = 0; d0 < P_HD; d0 += 4) {
        tile_regs_acquire();
        fpu_mul4(CB_Q, CB_IR, d0, 0, 0);
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t d = 0; d < 4; ++d) {
            copy_tile(CB_S16, d0 + d, 4 + d);
        }
        mul_binary_tile_init();
        for (uint32_t d = 0; d < 4; ++d) {
            mul_binary_tile(d, 4 + d, d);
        }
        if (d0 == 0) {
            copy_init(CB_S16);
            copy_tile(CB_S16, P_HD + 0, 4);  // cos0
            copy_tile(CB_S16, P_HD + 1, 5);  // sin0
            copy_tile(CB_S16, P_HD + 2, 6);  // cos1
            copy_tile(CB_S16, P_HD + 3, 7);  // sin1
            mul_binary_tile_init();
            mul_binary_tile(1, 5, 5);
            mul_binary_tile(1, 6, 1);
            mul_binary_tile(0, 7, 7);
            mul_binary_tile(0, 4, 0);
            add_binary_tile_init();
            add_binary_tile(0, 5, 0);
            add_binary_tile(1, 7, 1);
        }
        tile_regs_commit();
        cb_reserve_back(ocb, 4);
        tile_regs_wait();
        pack4(0, ocb);
        tile_regs_release();
        cb_push_back(ocb, 4);
    }

    cb_pop_front(CB_IR, 1);
    cb_pop_front(CB_Q, P_HD);
    cb_pop_front(CB_S16, P_HD + 4);
}

// Single-pass causal FlashAttention (PT <= 8, [d, t] K layout ROW_MOP Q@K^T + fast SFPU + bfp8 ctx)!
G05_OS void run_fattn(const TOp& o) {
    constexpr uint32_t KV_V = PT * P_HD;
    cb_point(CB_Q, o.a[OA_Q], 2 * P_HD, T16);
    cb_point(CB_W8, o.a[OA_KV], 2 * PT * P_HD, T8);
    cb_point(CB_MSK, o.a[OA_MSK], PT, T16);
    cb_point(CB_SS, o.a[OA_SS], PT, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 1, T32);
    cb_point(CB_O8, o.a[OA_O8], P_HD, T8);

    cb_wait_front(CB_Q, 2 * P_HD);
    cb_wait_front(CB_W8, 2 * PT * P_HD);
    cb_wait_front(CB_MSK, PT);

    // 1. S = Q @ K^T + mask (contiguous [t, d] K layout)
    cb_reserve_back(CB_SS, PT);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_W8, 1);
    for (uint32_t i = 0; i < PT; ++i) {
        for (uint32_t d = 0; d < P_HD; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_W8, d, i * P_HD + d, i);
        }
    }
    add_acc_init(CB_MSK, CB_CONST);
    for (uint32_t i = 0; i < PT; ++i) {
        add_acc(CB_MSK, CB_CONST, i, CST_ZERO, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < PT; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, PT);
    cb_wait_front(CB_SS, PT);

    // 2. M = rowmax(S)
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < PT; ++i) {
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
    for (uint32_t i = 0; i < PT; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        fast_exp(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, PT);
    cb_reserve_back(CB_SS, PT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < PT; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, PT);
    cb_wait_front(CB_SS, PT);
    cb_pop_front(CB_M, 1);

    // 4. L = 1 / rowsum(P) (LoFi ROW_MOP + fast_recip)
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, PT)));
    UNPACK(({
        for (uint32_t i = 0; i < PT; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, PT);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, PT)));
    fast_recip_init();
    fast_recip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);
    cb_wait_front(CB_PL, 1);

    // 5. O = (P @ V) * (1/L) * sigmoid(Gate) -> bfp8 CB_O8
    for (uint32_t d0 = 0; d0 < P_HD; d0 += 4) {
        cb_reserve_back(CB_O8, 4);
        tile_regs_acquire();
        reconfig_data_format(CB_W8, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_W8, 0, 4, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_W8, 0, 4, 1, PT)));
        UNPACK(({
            for (uint32_t i = 0; i < PT; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_W8, i, KV_V + i * P_HD + d0, 4, 1, PT);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 4, 1, PT)));
        load(CB_PL, 0, 4);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 4, j);
        }
        reconfig_data_format_srca(CB_Q);
        copy_init(CB_Q);
        for (uint32_t j = 0; j < 4; ++j) {
            copy_tile(CB_Q, P_HD + d0 + j, 4 + j);
        }
        fast_sigmoid_init();
        for (uint32_t j = 0; j < 4; ++j) {
            fast_sigmoid(4 + j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 4 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack4(0, CB_O8);
        tile_regs_release();
        cb_push_back(CB_O8, 4);
    }

    cb_pop_front(CB_PL, 1);
    cb_pop_front(CB_SS, PT);
    cb_pop_front(CB_Q, 2 * P_HD);
    cb_pop_front(CB_W8, 2 * PT * P_HD);
    cb_pop_front(CB_MSK, PT);
}

// 96-core 2x-parallel GatedDeltaNet Causal Conv1d (bit-exact LoFi binary {0,1} shift matmuls + fast SiLU + fast rsqrt)!
G05_OS void run_gdn_conv(const TOp& o) {
    constexpr uint32_t Q_SCALE_BITS = 0x3DB504F3u;
    const uint32_t comp = o.arg0;
    const uint32_t half = o.arg1 >> 16;
    const uint32_t n_t = o.arg1 & 0xFFFFu;
    const uint32_t n_read = n_t + half;
    const bool do_l2 = (comp != 2);

    cb_point(CB_Q, o.a[OA_Q], n_read * GDN_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 1, T16);
    cb_point(CB_G_F0, o.a[OA_G0], GDN_HD, T32);
    cb_point(CB_IR, o.a[OA_IR], 2, T32);
    cb_point(CB_O16, o.a[OA_O16], 2 * GDN_HD, T16);

    cb_wait_front(CB_Q, n_read * GDN_HD);
    cb_wait_front(CB_KV, 1);

    for (uint32_t k = 0; k < n_t; ++k) {
        const uint32_t q_cur = (k + half) * GDN_HD;
        const bool has_prev = (half != 0) || (k > 0);
        const uint32_t q_prev = q_cur - GDN_HD;
        const uint32_t dst_cb = do_l2 ? CB_G_F0 : CB_O16;
        cb_reserve_back(dst_cb, GDN_HD);
        for (uint32_t d = 0; d < GDN_HD; ++d) {
            tile_regs_acquire();
            // S1..S3 and T1..T3 are binary {0, 1} permutation matrices -> LoFi is 100% BIT-EXACT & 4x faster!
            mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_Q);
            mm_f<MathFidelity::LoFi>(CB_CONST, CB_Q, CST_S1, q_cur + d, 1);
            mm_f<MathFidelity::LoFi>(CB_CONST, CB_Q, CST_S2, q_cur + d, 2);
            mm_f<MathFidelity::LoFi>(CB_CONST, CB_Q, CST_S3, q_cur + d, 3);
            if (has_prev) {
                mm_f<MathFidelity::LoFi>(CB_CONST, CB_Q, CST_T1, q_prev + d, 1);
                mm_f<MathFidelity::LoFi>(CB_CONST, CB_Q, CST_T2, q_prev + d, 2);
                mm_f<MathFidelity::LoFi>(CB_CONST, CB_Q, CST_T3, q_prev + d, 3);
            }
            load(CB_Q, q_cur + d, 0);
            // Compact 1-tile conv_w via hardware BroadcastType::ROW (row = tap*4 + d) -> 16x less DRAM!
            reconfig_data_format(CB_CONST, CB_KV);
            add_bcast_rows_init(CB_CONST, CB_KV);
            for (uint32_t tap = 0; tap < 4; ++tap) {
                add_tiles_bcast_rows(CB_CONST, CB_KV, CST_ZERO, 0, 4 + tap, tap * 4 + d);
            }
            mul_binary_tile_init();
            for (uint32_t tap = 0; tap < 4; ++tap) {
                mul_binary_tile(tap, 4 + tap, tap);
            }
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 3, 2);
            add_binary_tile(0, 2, 0);
            fast_silu_init();
            fast_silu(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, dst_cb, d);
            tile_regs_release();
        }
        cb_push_back(dst_cb, GDN_HD);

        if (do_l2) {
            cb_wait_front(CB_G_F0, GDN_HD);
            cb_reserve_back(CB_IR, 1);
            tile_regs_acquire();
            mul_acc_init(CB_G_F0, CB_G_F0);
            for (uint32_t d = 0; d < GDN_HD; ++d) {
                mul_acc(CB_G_F0, CB_G_F0, d, d, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_IR, 0);
            tile_regs_release();
            cb_push_back(CB_IR, 1);
            cb_wait_front(CB_IR, 1);

            tile_regs_acquire();
            mm_init_f<MathFidelity::LoFi>(CB_IR, CB_CONST);
            mm_f<MathFidelity::LoFi>(CB_IR, CB_CONST, 0, CST_ONES, 0);
            fadd_scalar(0, EPS_RMS);
            fast_rsqrt_init();
            fast_rsqrt(0);
            if (comp == 0) {
                fscale(0, Q_SCALE_BITS);
            }
            tile_regs_commit();
            cb_pop_front(CB_IR, 1);
            cb_reserve_back(CB_IR, 1);
            tile_regs_wait();
            pack_to(0, CB_IR, 0);
            tile_regs_release();
            cb_push_back(CB_IR, 1);
            cb_wait_front(CB_IR, 1);

            cb_reserve_back(CB_O16, GDN_HD);
            tile_regs_acquire();
            fpu_mul4(CB_G_F0, CB_IR, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack4(0, CB_O16);
            tile_regs_release();
            cb_push_back(CB_O16, GDN_HD);
            cb_pop_front(CB_IR, 1);
            cb_pop_front(CB_G_F0, GDN_HD);
        }
    }
    cb_pop_front(CB_Q, n_read * GDN_HD);
    cb_pop_front(CB_KV, 1);
}

// Shared Steps 1..8 chunk prep helper:
//   - If remote_pack == false (leader w==0 local chunk i): leaves outputs in internal CBs (CB_PL/CB_G_F1, CB_G_F5, CB_G_F2, CB_G_F4, CB_G_F3)
//   - If remote_pack == true  (worker w=1..5 remote chunk i): packs 18 fp32 tiles straight into CB_O32:
//       [0..3]=new_values, [4..7]=neg_KCD, [8..11]=Q_dec, [12..15]=K_dec^T, [16]=chunk_d, [17]=intra!
G05_NOINL void gdn_prep_chunk(uint32_t i, uint32_t neg_a_bits, uint32_t dt_bias_bits, bool remote_pack) {
    constexpr uint32_t ONE_F32 = 0x3F800000u;
    constexpr uint32_t NEG_ONE_F32 = 0xBF800000u;
    constexpr uint32_t TWENTY_F32 = 0x41A00000u;

    cb_wait_front(CB_G_IN, 12);
    cb_wait_front(CB_S16, 2);

    // ---- 1. decay_i -> sc[0], beta_i -> sc[1]
    cb_reserve_back(CB_G_F3, 2);
    tile_regs_acquire();
    load(CB_S16, 0, 0);
    fadd_scalar(0, dt_bias_bits);
    softplus_tile_init();
    softplus_tile(0, ONE_F32, ONE_F32, TWENTY_F32);
    fscale(0, neg_a_bits);
    load(CB_S16, 1, 1);
    fast_sigmoid_init();
    fast_sigmoid(1);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_G_F3, 0);
    pack_to(1, CB_G_F3, 1);
    tile_regs_release();
    cb_push_back(CB_G_F3, 2);
    cb_wait_front(CB_G_F3, 2);
    cb_pop_front(CB_S16, 2);

    // ---- 2. cum_decay = L_ONES @ decay -> sc[2] & u0[0]
    cb_reserve_back(CB_G_F3, 1);
    cb_reserve_back(CB_G_U0, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_G_F3);
    mm_f<MathFidelity::LoFi>(CB_CONST, CB_G_F3, CST_L_ONES, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_G_F3, 0);
    pack_to(0, CB_G_U0, 0);
    tile_regs_release();
    cb_push_back(CB_G_F3, 1);
    cb_push_back(CB_G_U0, 1);
    cb_wait_front(CB_G_F3, 3);
    cb_wait_front(CB_G_U0, 1);

    // ---- 3. pairwise_decay -> u0[1]; exp_cum -> sc[3]
    cb_reserve_back(CB_G_F3, 1);
    cb_reserve_back(CB_G_U0, 1);
    tile_regs_acquire();
    load(CB_G_U0, 0, 0);
    load(CB_G_U0, 0, 1);
    transpose_dest_init<true>();
    transpose_dest<true>(1);
    fsub(0, 1, 2);
    load(CB_CONST, CST_UP_NEG, 3);
    fadd(2, 3, 2);
    fast_exp_init();
    fast_exp(2);
    fast_exp(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_G_F3, 0);
    pack_to(2, CB_G_U0, 0);
    tile_regs_release();
    cb_push_back(CB_G_F3, 1);
    cb_push_back(CB_G_U0, 1);
    cb_wait_front(CB_G_F3, 4);
    cb_wait_front(CB_G_U0, 2);

    // ---- 4. chunk_decay -> sc[4] (& CB_O32[16] if remote); exp_end_minus_cum -> sc[5]
    if (remote_pack) {
        cb_reserve_back(CB_O32, 18);
    }
    cb_reserve_back(CB_G_F3, 2);
    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_G_F3);
    mm_f<MathFidelity::LoFi>(CB_CONST, CB_G_F3, CST_LAST_ROW, 2, 0);
    load(CB_G_U0, 0, 1);
    fsub(0, 1, 1);
    fast_exp_init();
    fast_exp(0);
    fast_exp(1);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_G_F3, 0);
    pack_to(1, CB_G_F3, 1);
    if (remote_pack) {
        pack_to(0, CB_O32, 16);
    }
    tile_regs_release();
    cb_push_back(CB_G_F3, 2);
    cb_wait_front(CB_G_F3, 6);

    // ---- 5. Fused V_beta (-> CB_SCR) & K_beta (-> CB_G_F1)
    cb_reserve_back(CB_SCR, 4);
    cb_reserve_back(CB_G_F1, 4);
    tile_regs_acquire();
    fpu_mul4(CB_G_IN, CB_G_F3, 8, 1, 0);
    fpu_mul4(CB_G_IN, CB_G_F3, 4, 1, 4);
    tile_regs_commit();
    tile_regs_wait();
    pack4(0, CB_SCR);
    pack4(4, CB_G_F1);
    tile_regs_release();
    cb_push_back(CB_SCR, 4);
    cb_push_back(CB_G_F1, 4);
    cb_wait_front(CB_SCR, 4);
    cb_wait_front(CB_G_F1, 4);

    if (i > 0) {
        cb_reserve_back(CB_G_F5, 4);
        tile_regs_acquire();
        fpu_mul4(CB_G_F1, CB_G_F3, 0, 3, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack4(0, CB_G_F5);
        tile_regs_release();
        cb_push_back(CB_G_F5, 4);
        cb_wait_front(CB_G_F5, 4);
    }

    // ---- 6. ut_system -> CB_G_L; intra -> sc[6] (& CB_O32[17] if remote)
    cb_reserve_back(CB_G_L, 1);
    if (!remote_pack) {
        cb_reserve_back(CB_G_F3, 1);
    }
    tile_regs_acquire();
    mm_init_f<GDN_FID>(CB_G_F1, CB_G_IN, 1);
    for (uint32_t d = 0; d < 4; ++d) {
        mm_f<GDN_FID>(CB_G_F1, CB_G_IN, d, 4 + d, 0);
    }
    mm_init_f<GDN_FID>(CB_G_IN, CB_G_IN, 1);
    for (uint32_t d = 0; d < 4; ++d) {
        mm_f<GDN_FID>(CB_G_IN, CB_G_IN, d, 4 + d, 1);
    }
    load(CB_G_U0, 1, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 2, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_G_L, 0);
    if (remote_pack) {
        pack_to(1, CB_O32, 17);
    } else {
        pack_to(1, CB_G_F3, 0);
    }
    tile_regs_release();
    cb_push_back(CB_G_L, 1);
    cb_wait_front(CB_G_L, 1);
    if (!remote_pack) {
        cb_push_back(CB_G_F3, 1);
        cb_wait_front(CB_G_F3, 7);
    }
    cb_pop_front(CB_G_F1, 4);
    cb_pop_front(CB_G_U0, 2);

    // ---- 7. Fused Q_dec (i > 0) & K_dec^T (i + 1 < PT)
    if (i > 0 || i + 1 < PT) {
        if (!remote_pack) {
            if (i > 0) {
                cb_reserve_back(CB_G_F2, 4);
            }
            if (i + 1 < PT) {
                cb_reserve_back(CB_G_F4, 4);
            }
        }
        tile_regs_acquire();
        if (i > 0) {
            fpu_mul4(CB_G_IN, CB_G_F3, 0, 3, 0);
        }
        if (i + 1 < PT) {
            fpu_mul4(CB_G_IN, CB_G_F3, 4, 5, 4);
            transpose_dest_init<true>();
            for (uint32_t d = 0; d < 4; ++d) {
                transpose_dest<true>(4 + d);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        if (remote_pack) {
            if (i > 0) {
                pack4(0, CB_O32, 8);
            }
            if (i + 1 < PT) {
                pack4(4, CB_O32, 12);
            }
        } else {
            if (i > 0) {
                pack4(0, CB_G_F2);
            }
            if (i + 1 < PT) {
                pack4(4, CB_G_F4);
            }
        }
        tile_regs_release();
        if (!remote_pack) {
            if (i > 0) {
                cb_push_back(CB_G_F2, 4);
                cb_wait_front(CB_G_F2, 4);
            }
            if (i + 1 < PT) {
                cb_push_back(CB_G_F4, 4);
                cb_wait_front(CB_G_F4, 4);
            }
        }
    }
    cb_pop_front(CB_G_IN, 12);
    if (remote_pack) {
        cb_pop_front(CB_G_F3, 6);
    }

    // ---- 8a. 1x SFPU Forward-Substitution (L M = I) -> CB_G_L
    tile_regs_acquire();
    load(CB_CONST, CST_IDENT, 0);
    triangle_solve_tile_init();
    triangle_solve_tile<DataFormat::Float32>(CB_G_L, 0, 0, 1);
    tile_regs_commit();
    cb_pop_front(CB_G_L, 1);
    cb_reserve_back(CB_G_L, 1);
    tile_regs_wait();
    pack_to(1, CB_G_L, 0);
    tile_regs_release();
    cb_push_back(CB_G_L, 1);
    cb_wait_front(CB_G_L, 1);

    // ---- 8b + 8c. new_values = M @ V_beta & neg_KCD = -(M @ dec_KB)
    if (remote_pack) {
        // Remote workers always have i > 0 -> fuse 8b & 8c into ONE tile_regs_acquire!
        tile_regs_acquire();
        mm_gdn_ct4(CB_G_L, CB_SCR, 0, 0, 1, 4, 0);
        mm_gdn_ct4(CB_G_L, CB_G_F5, 0, 0, 1, 4, 4);
        binop_with_scalar_tile_init();
        for (uint32_t d = 0; d < 4; ++d) {
            mul_unary_tile(4 + d, NEG_ONE_F32);
        }
        tile_regs_commit();
        cb_pop_front(CB_SCR, 4);
        cb_pop_front(CB_G_F5, 4);
        tile_regs_wait();
        pack4(0, CB_O32, 0);
        pack4(4, CB_O32, 4);
        tile_regs_release();
        cb_pop_front(CB_G_L, 1);
        cb_push_back(CB_O32, 18);
        return;
    }

    {
        const uint32_t nv_cb = (i == 0) ? CB_G_F1 : CB_PL;
        cb_reserve_back(nv_cb, 4);
        tile_regs_acquire();
        mm_gdn_ct4(CB_G_L, CB_SCR, 0, 0, 1, 4, 0);
        tile_regs_commit();
        cb_pop_front(CB_SCR, 4);
        tile_regs_wait();
        pack4(0, nv_cb);
        tile_regs_release();
        cb_push_back(nv_cb, 4);
        cb_wait_front(nv_cb, 4);
    }

    if (i > 0) {
        tile_regs_acquire();
        mm_gdn_ct4(CB_G_L, CB_G_F5, 0, 0, 1, 4, 0);
        binop_with_scalar_tile_init();
        for (uint32_t d = 0; d < 4; ++d) {
            mul_unary_tile(d, NEG_ONE_F32);
        }
        tile_regs_commit();
        cb_pop_front(CB_G_F5, 4);
        cb_reserve_back(CB_G_F5, 4);
        tile_regs_wait();
        pack4(0, CB_G_F5);
        tile_regs_release();
        cb_push_back(CB_G_F5, 4);
        cb_wait_front(CB_G_F5, 4);
    }
    cb_pop_front(CB_G_L, 1);
}

// Reusable Step-10 Qwen3_5RMSNormGated(in_cb[0..3], CB_KV[0..3]) -> bfp8 CB_O8[0..3] (runs on ALL 96 workers!)
G05_NOINL void gdn_rmsnorm_gated(uint32_t in_cb) {
    cb_wait_front(in_cb, 4);
    cb_wait_front(CB_KV, 4);

    cb_reserve_back(CB_IR, 1);
    tile_regs_acquire();
    mul_acc_init(in_cb, in_cb);
    for (uint32_t d = 0; d < 4; ++d) {
        mul_acc(in_cb, in_cb, d, d, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_IR, 0);
    tile_regs_release();
    cb_push_back(CB_IR, 1);
    cb_wait_front(CB_IR, 1);

    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_IR, CB_CONST);
    mm_f<MathFidelity::LoFi>(CB_IR, CB_CONST, 0, CST_ONES, 0);
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_128, EPS_RMS>(0);
    tile_regs_commit();
    cb_pop_front(CB_IR, 1);
    cb_reserve_back(CB_IR, 1);
    tile_regs_wait();
    pack_to(0, CB_IR, 0);
    tile_regs_release();
    cb_push_back(CB_IR, 1);
    cb_wait_front(CB_IR, 1);

    cb_reserve_back(CB_O8, 4);
    tile_regs_acquire();
    fpu_mul4(in_cb, CB_IR, 0, 0, 0);
    reconfig_data_format_srca(CB_Q);
    copy_init(CB_Q);
    for (uint32_t d = 0; d < 4; ++d) {
        copy_tile(CB_Q, d, 4 + d);
    }
    mul_binary_tile_init();
    for (uint32_t d = 0; d < 4; ++d) {
        mul_binary_tile(d, 4 + d, d);
    }
    reconfig_data_format_srca(CB_KV);
    copy_init(CB_KV);
    for (uint32_t d = 0; d < 4; ++d) {
        copy_tile(CB_KV, d, 4 + d);
    }
    fast_silu_init();
    for (uint32_t d = 0; d < 4; ++d) {
        fast_silu(4 + d);
    }
    mul_binary_tile_init();
    for (uint32_t d = 0; d < 4; ++d) {
        mul_binary_tile(d, 4 + d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack4(0, CB_O8);
    tile_regs_release();
    cb_push_back(CB_O8, 4);

    cb_pop_front(CB_IR, 1);
    cb_pop_front(in_cb, 4);
    cb_pop_front(CB_KV, 4);
}

// 96-core Parallel GatedDeltaNet Chunked Delta Rule (parallel Steps 1-8 AND parallel Step 10!)
G05_OS void run_gdn_scan(const TOp& o) {
    const uint32_t neg_a_bits = o.arg0;
    const uint32_t dt_bias_bits = o.arg1;
    const uint32_t w = o.p0;  // 0 = head leader, 1..5 = remote parallel prep + norm workers!

    cb_point(CB_G_IN, o.a[OA_GIN], 12, T16);
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_Q, o.a[OA_Q], 4, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * 4, T16);
    cb_point(CB_O8, o.a[OA_O8], 2 * GDN_HD, T8);
    cb_point(CB_G_F1, o.a[OA_G1], 4, T32);
    cb_point(CB_G_F3, o.a[OA_G3], (w == 0) ? 7 : 6, T32);
    cb_point(CB_G_F5, o.a[OA_G5], 8, T32);
    cb_point(CB_G_L, o.a[OA_GL], 1, T32);
    cb_point(CB_G_U0, o.a[OA_GU0], 2, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 4, T32);
    cb_point(CB_IR, o.a[OA_IR], 2, T32);

    cb_wait_front(CB_Q, 4);

    if (w != 0) {
        cb_point(CB_O32, o.a[OA_O32], 18, T32);
        cb_point(CB_R, o.a[OA_R], 4, T32);
        for (uint32_t i = w; i < PT; i += GDN_SCAN_W) {
            gdn_prep_chunk(i, neg_a_bits, dt_bias_bits, true);
            gdn_rmsnorm_gated(CB_R);
        }
        cb_pop_front(CB_Q, 4);
        return;
    }

    // Leader w == 0
    cb_point(CB_S32, o.a[OA_S32], 5 * 4, T32);
    cb_point(CB_X32, o.a[OA_X32], 5 * 14, T32);
    cb_point(CB_O32, o.a[OA_R], 8, T32);  // double-buffered 2x4t remote out staging!
    cb_point(CB_G_F0, o.a[OA_G0], 32, T32);
    cb_point(CB_G_F2, o.a[OA_G2], 4, T32);
    cb_point(CB_G_F4, o.a[OA_G4], 4, T32);
    cb_point(CB_PL, o.a[OA_PL], 4, T32);

    for (uint32_t i = 0; i < PT; ++i) {
        const bool is_local = ((i % GDN_SCAN_W) == 0u);
        if (is_local) {
            gdn_prep_chunk(i, neg_a_bits, dt_bias_bits, false);
        } else {
            cb_wait_front(CB_S32, 4);
            cb_wait_front(CB_X32, 14);
        }

        const uint32_t nv_cb = is_local ? CB_PL : CB_S32;
        const uint32_t neg_cb = is_local ? CB_G_F5 : CB_X32;
        const uint32_t qdec_cb = is_local ? CB_G_F2 : CB_X32;
        const uint32_t qdec_off = is_local ? 0u : 4u;
        const uint32_t kdect_cb = is_local ? CB_G_F4 : CB_X32;
        const uint32_t kdect_off = is_local ? 0u : 8u;
        const uint32_t cd_cb = is_local ? CB_G_F3 : CB_X32;
        const uint32_t cd_idx = is_local ? 4u : 12u;
        const uint32_t intra_cb = is_local ? CB_G_F3 : CB_X32;
        const uint32_t intra_idx = is_local ? 6u : 13u;

        if (i > 0) {
            cb_wait_front(CB_G_F0, 16);
            // 9a. v_new = new_values + neg_KCD @ S_cur -> CB_G_F1
            cb_reserve_back(CB_G_F1, 4);
            tile_regs_acquire();
            reconfig_data_format_srca(nv_cb);
            copy_init(nv_cb);
            for (uint32_t c = 0; c < 4; ++c) {
                copy_tile(nv_cb, c, c);
            }
            mm_gdn_ct4(neg_cb, CB_G_F0, 0, 0, 4, 4, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack4(0, CB_G_F1);
            tile_regs_release();
            cb_push_back(CB_G_F1, 4);
            cb_wait_front(CB_G_F1, 4);
            if (is_local) {
                cb_pop_front(CB_PL, 4);
                cb_pop_front(CB_G_F5, 4);
            } else {
                cb_pop_front(CB_S32, 4);
            }
        }

        // 9b. out = Q_dec @ S_cur + intra @ v_new -> local CB_SCR or remote CB_O32!
        const uint32_t out_cb = is_local ? CB_SCR : CB_O32;
        cb_reserve_back(out_cb, 4);
        tile_regs_acquire();
        if (i > 0) {
            mm_gdn_ct4(qdec_cb, CB_G_F0, qdec_off, 0, 4, 4, 0);
        }
        mm_gdn_ct4(intra_cb, CB_G_F1, intra_idx, 0, 1, 4, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack4(0, out_cb);
        tile_regs_release();
        cb_push_back(out_cb, 4);
        if (is_local && i > 0) {
            cb_pop_front(CB_G_F2, 4);
        }

        // 9c. S_nxt = S_cur * chunk_decay + K_dec^T @ v_new (runs IMMEDIATELY while remote worker runs Step 10!)
        if (i + 1 < PT) {
            cb_reserve_back(CB_G_F0, 16);
            for (uint32_t r0 = 0; r0 < 4; r0 += 2) {
                tile_regs_acquire();
                if (i > 0) {
                    fpu_mul4(CB_G_F0, cd_cb, r0 * 4, cd_idx, 0);
                    fpu_mul4(CB_G_F0, cd_cb, (r0 + 1) * 4, cd_idx, 4);
                }
                mm_gdn_ct4(kdect_cb, CB_G_F1, kdect_off + r0, 0, 1, 4, 0);
                mm_gdn_ct4(kdect_cb, CB_G_F1, kdect_off + r0 + 1, 0, 1, 4, 4);
                tile_regs_commit();
                tile_regs_wait();
                pack4(0, CB_G_F0, r0 * 4);
                pack4(4, CB_G_F0, (r0 + 1) * 4);
                tile_regs_release();
            }
            cb_push_back(CB_G_F0, 16);
            if (is_local) {
                cb_pop_front(CB_G_F4, 4);
            }
        }
        if (i > 0) {
            cb_pop_front(CB_G_F0, 16);
        }
        cb_pop_front(CB_G_F1, 4);
        if (is_local) {
            cb_pop_front(CB_G_F3, 7);
            gdn_rmsnorm_gated(CB_SCR);
        } else {
            cb_pop_front(CB_X32, 14);
        }
    }
    cb_pop_front(CB_Q, 4);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_GDN_N);
    TOp o;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        read_opd(o);
        switch (o.kind) {
            case K_MM: run_mm(o); break;
            case K_RMS: run_rms(o); break;
            case K_LN: run_ln(o); break;
            case K_QKNORM: run_qknorm(o); break;
            case K_FATTN: run_fattn(o); break;
            case K_GDN_CONV: run_gdn_conv(o); break;
            case K_GDN_SCAN: run_gdn_scan(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_CONST, CST_GDN_N);
}
