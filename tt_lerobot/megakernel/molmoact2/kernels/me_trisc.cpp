// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (MOLMO_EXPERT) TRISC:
//   - Reads runtime (num_steps, dt_bits) from CB_OPD header (zero trace recapture!)
//   - Phase 1: One-time 36L Context KV projection + context_norm(768) + k_norm(96)
//   - Phase 2: Permanent L1 residual CB_XRES + 36L AdaLN-Zero DiT (Self-Attn w/ QK-RMSNorm &
//     exact 96D split-half RoPE via P_ROT96, Cross-Attn w/ Q-RMSNorm over KC/VC, SwiGLU MLP=3072)
//     + masked FinalLayer + Euler update x_t += dt * v_t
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
#include "me_defs.hpp"

using namespace molmo;
using namespace me;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_ED = get_compile_time_arg_val(CT_INV_ED);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);
constexpr uint32_t Q_SCALE = get_compile_time_arg_val(CT_Q_SCALE);

#ifdef MOLMO_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(MOLMO_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi3;
#endif
#ifdef MOLMO_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(MOLMO_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi3;
#endif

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

template <uint32_t CT_DIM>
MO_NOINL void mm_block(uint32_t in0, uint32_t wcb, uint32_t kt, uint32_t in0_off = 0, uint32_t w_off = 0, uint32_t dst0 = 0) {
    reconfig_data_format(wcb, in0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(in0, wcb, 0, CT_DIM, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, CT_DIM, 1, kt)));
    for (uint32_t k = 0; k < kt; ++k) {
        UNPACK((llk_unpack_AB_matmul(in0, wcb, in0_off + k, w_off + CT_DIM * k, CT_DIM, 1, kt)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(dst0, CT_DIM, 1)));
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
MO_NOINL void fexp(uint32_t a) {
    exp_tile_init<false>();
    exp_tile<false>(a);
}
MO_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
MO_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
MO_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, layer, step, arg0, arg1;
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

// Phase 1a: Resident W_ctx_k/v projection across assigned row tiles
MO_OS void run_prectx_mm(const TOp& o) {
    cb_point(CB_W16, o.a[OA_W], 128, T16);
    cb_point(CB_IN0, o.a[OA_IN0], 128, T16);
    cb_point(CB_O16, o.a[OA_O16], 16, T16);
    cb_wait_front(CB_W16, 128);
    for (uint32_t it = 0; it < o.arg0; ++it) {
        cb_wait_front(CB_IN0, 64);
        tile_regs_acquire();
        mm_block<2>(CB_IN0, CB_W16, V_NKV, 0, 0, 0);
        mm_block<2>(CB_IN0, CB_W16, V_NKV, V_NKV, 64, 2);
        tile_regs_commit();
        cb_pop_front(CB_IN0, 64);
        cb_reserve_back(CB_O16, 4);
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) {
            pack_to(i, CB_O16, i);
        }
        tile_regs_release();
        cb_push_back(CB_O16, 4);
    }
    cb_pop_front(CB_W16, 128);
}

// Phase 1b: In-place context_norm(768) + per-head k_norm(96) on KC, and context_norm(768) on VC
MO_HOT void rms_rstd_cb(uint32_t src_cb, uint32_t t0, uint32_t nt, uint32_t inv_dim_bits, bool scale_q = false) {
    tile_regs_acquire();
    mul_acc_init(src_cb, src_cb);
    for (uint32_t d = 0; d < nt; ++d) {
        mul_acc(src_cb, src_cb, t0 + d, t0 + d, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_D, 1);
    tile_regs_wait();
    pack_to(0, CB_D, 0);
    tile_regs_release();
    cb_push_back(CB_D, 1);
    cb_wait_front(CB_D, 1);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_D, CB_CONST);
    mm_f<MathFidelity::HiFi4>(CB_D, CB_CONST, 0, CST_ONES, 0);
    fscale(0, inv_dim_bits);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_E);
    rsqrt_tile_init();
    rsqrt_tile(0);
    if (scale_q) {
        fscale(0, Q_SCALE);
    }
    tile_regs_commit();
    cb_pop_front(CB_D, 1);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);
}

MO_OS void run_prectx_norm(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], E_D, T16);
    cb_point(CB_HEAD, o.a[OA_HEAD], E_D, T16);
    cb_point(CB_D, o.a[OA_D], 2, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_O16, o.a[OA_O16], E_D, T16);

    for (uint32_t it = 0; it < o.arg0; ++it) {
        // 1. K: context_norm(768) -> CB_HEAD, then per-head k_norm(96) -> CB_O16
        cb_wait_front(CB_IN0, E_D);
        rms_rstd_cb(CB_IN0, 0, E_D, INV_ED, false);
        for (uint32_t t0 = 0; t0 < E_D; t0 += 4) {
            tile_regs_acquire();
            fpu_mul_init(CB_IN0, CB_SCR);
            for (uint32_t j = 0; j < 4; ++j) {
                fpu_mul(CB_IN0, CB_SCR, t0 + j, 0, j);
            }
            tile_regs_commit();
            cb_reserve_back(CB_HEAD, 4);
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_to(j, CB_HEAD, j);
            }
            tile_regs_release();
            cb_push_back(CB_HEAD, 4);
        }
        cb_pop_front(CB_SCR, 1);
        cb_pop_front(CB_IN0, E_D);

        cb_wait_front(CB_HEAD, E_D);
        for (uint32_t h = 0; h < E_HEADS; ++h) {
            rms_rstd_cb(CB_HEAD, h * E_HD, E_HD, INV_HD, false);
            tile_regs_acquire();
            fpu_mul_init(CB_HEAD, CB_SCR);
            for (uint32_t d = 0; d < E_HD; ++d) {
                fpu_mul(CB_HEAD, CB_SCR, h * E_HD + d, 0, d);
            }
            tile_regs_commit();
            cb_pop_front(CB_SCR, 1);
            cb_reserve_back(CB_O16, E_HD);
            tile_regs_wait();
            for (uint32_t d = 0; d < E_HD; ++d) {
                pack_to(d, CB_O16, d);
            }
            tile_regs_release();
            cb_push_back(CB_O16, E_HD);
        }
        cb_pop_front(CB_HEAD, E_D);

        // 2. V: context_norm(768) -> CB_O16
        cb_wait_front(CB_IN0, E_D);
        rms_rstd_cb(CB_IN0, 0, E_D, INV_ED, false);
        for (uint32_t t0 = 0; t0 < E_D; t0 += 4) {
            tile_regs_acquire();
            fpu_mul_init(CB_IN0, CB_SCR);
            for (uint32_t j = 0; j < 4; ++j) {
                fpu_mul(CB_IN0, CB_SCR, t0 + j, 0, j);
            }
            tile_regs_commit();
            cb_reserve_back(CB_O16, 4);
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_to(j, CB_O16, j);
            }
            tile_regs_release();
            cb_push_back(CB_O16, 4);
        }
        cb_pop_front(CB_SCR, 1);
        cb_pop_front(CB_IN0, E_D);
    }
}

MO_HOT void run_hub_rstd(const TOp& o) {
    cb_point(CB_STAT, o.a[OA_STAT], E_D, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    cb_wait_front(CB_STAT, E_D);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
    for (uint32_t n = 0; n < E_D; ++n) {
        mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, n, CST_ONES, 0);
    }
    fscale(0, INV_ED);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_E);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);
    cb_pop_front(CB_STAT, E_D);
}

MO_OS void run_in(const TOp& o) {
    const uint32_t icb = (o.step == 0) ? CB_X32 : CB_IN0;
    if (o.step == 0) {
        cb_point(CB_X32, o.a[OA_X32], 1, T32);
    } else {
        cb_point(CB_IN0, o.a[OA_IN0], 1, T16);
    }
    cb_point(CB_W16, o.a[OA_W], 1, T16);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);

    cb_wait_front(icb, 1);
    cb_wait_front(CB_W16, 1);
    cb_wait_front(CB_S16, 1);
    if (o.arg1) {
        cb_wait_front(CB_XRES, 1);
        cb_pop_front(CB_XRES, 1);
    }
    tile_regs_acquire();
    load(CB_S16, 0, 0);
    mm_block<1>(icb, CB_W16, 1);
    fmul(0, 0, 1);  // x^2
    tile_regs_commit();
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(1, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_O32, 1);
    cb_pop_front(icb, 1);
    cb_pop_front(CB_W16, 1);
    cb_pop_front(CB_S16, 1);
}

// AdaLN-Zero modulation: xn = CB_XRES * CB_RSTD * (1 + scale) + shift (peeks CB_XRES!)
MO_OS void run_adanorm(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_O16, o.a[OA_O16], 1, T16);
    cb_wait_front(CB_XRES, 1);
    cb_wait_front(CB_RSTD, 1);
    cb_wait_front(CB_S16, 2);

    tile_regs_acquire();
    load(CB_XRES, 0, 0);
    load(CB_RSTD, 0, 4);
    load(CB_S16, 0, 5);  // 1 + scale
    load(CB_S16, 1, 6);  // shift
    fmul(0, 4, 0);
    fmul(0, 5, 0);
    fadd(0, 6, 0);
    tile_regs_commit();
    cb_reserve_back(CB_O16, 1);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);
    cb_pop_front(CB_RSTD, 1);
    cb_pop_front(CB_S16, 2);
}

// Fused Self-Attn QKV + QK-RMSNorm + Q-scale(1/sqrt(96)) + exact 96D split-half RoPE via P_ROT96!
MO_OS void run_self_qkv(const TOp& o) {
    const uint32_t h = o.arg0;
    const bool is_qk = (h < 2 * E_HEADS);
    const bool is_q = (h < E_HEADS);
    const uint32_t n16 = is_qk ? (E_HD + 15) : E_HD;

    cb_point(CB_IN0, o.a[OA_IN0], E_D, T16);
    cb_point(CB_W8, o.a[OA_W], E_D * E_HD, T8);
    cb_point(CB_S16, o.a[OA_S16], n16, T16);
    cb_point(CB_O16, o.a[OA_O16], E_HD, T16);
    if (is_qk) {
        cb_point(CB_HEAD, o.a[OA_HEAD], 2 * E_HD, T16);
        cb_point(CB_D, o.a[OA_D], 2, T32);
        cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    }

    cb_wait_front(CB_IN0, E_D);
    cb_wait_front(CB_W8, E_D * E_HD);
    cb_wait_front(CB_S16, n16);

    tile_regs_acquire();
    for (uint32_t d = 0; d < E_HD; ++d) {
        load(CB_S16, d, d);
    }
    mm_block<E_HD>(CB_IN0, CB_W8, E_D);
    tile_regs_commit();
    cb_pop_front(CB_IN0, E_D);
    cb_pop_front(CB_W8, E_D * E_HD);

    if (!is_qk) {
        cb_reserve_back(CB_O16, E_HD);
        tile_regs_wait();
        for (uint32_t d = 0; d < E_HD; ++d) {
            pack_to(d, CB_O16, d);
        }
        tile_regs_release();
        cb_push_back(CB_O16, E_HD);
        cb_pop_front(CB_S16, n16);
        return;
    }

    // Pack raw Q/K to CB_HEAD[0..2]
    cb_reserve_back(CB_HEAD, E_HD);
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_HEAD, d);
    }
    tile_regs_release();
    cb_push_back(CB_HEAD, E_HD);
    cb_wait_front(CB_HEAD, E_HD);

    // RMSNorm(96) (with 1/sqrt(96) folded into rstd for Q!)
    rms_rstd_cb(CB_HEAD, 0, E_HD, INV_HD, is_q);
    tile_regs_acquire();
    fpu_mul_init(CB_HEAD, CB_SCR);
    for (uint32_t d = 0; d < E_HD; ++d) {
        fpu_mul(CB_HEAD, CB_SCR, d, 0, d);
    }
    tile_regs_commit();
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_HEAD, E_HD);

    // Pack normalized Q/K into CB_HEAD[0..2]
    cb_reserve_back(CB_HEAD, E_HD);
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_HEAD, d);
    }
    tile_regs_release();
    cb_push_back(CB_HEAD, E_HD);
    cb_wait_front(CB_HEAD, E_HD);

    // Exact 96D split-half RoPE: x_rot = x @ P_ROT96, out = x * cos + x_rot * sin
    // CB_S16 layout: [0..2]=bias, [3..5]=cos, [6..8]=sin, [9..17]=P_ROT96 (3x3 row-major)
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_HEAD, CB_S16);
    for (uint32_t j = 0; j < E_HD; ++j) {
        for (uint32_t i = 0; i < E_HD; ++i) {
            mm_f<MathFidelity::HiFi4>(CB_HEAD, CB_S16, i, 9 + i * E_HD + j, j);
        }
    }
    for (uint32_t j = 0; j < E_HD; ++j) {
        load(CB_S16, 6 + j, 6);  // sin[j]
        fmul(j, 6, j);           // x_rot[j] * sin[j]
        load(CB_HEAD, j, 6);     // x_norm[j]
        load(CB_S16, 3 + j, 7);  // cos[j]
        fmul(6, 7, 6);           // x_norm[j] * cos[j]
        fadd(j, 6, j);           // out[j]
    }
    tile_regs_commit();
    cb_pop_front(CB_HEAD, E_HD);
    cb_pop_front(CB_S16, n16);

    cb_reserve_back(CB_O16, E_HD);
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, E_HD);
}

// 1-tile Bidirectional Self-Attention (10 valid tokens padded to 32, Q/K/V all in CB_ACT!)
MO_HOT void run_self_attn(const TOp& o) {
    const uint32_t h = o.arg0;
    const uint32_t q_off = h * E_HD;
    const uint32_t k_off = E_NATT + h * E_HD;
    const uint32_t v_off = 2 * E_NATT + h * E_HD;

    cb_point(CB_Q, o.a[OA_Q], 3 * E_NATT, T16);
    cb_point(CB_MSK, o.a[OA_MSK], 1, T16);
    cb_point(CB_SS, o.a[OA_SS], 1, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_O16, o.a[OA_O16], E_HD, T16);

    cb_wait_front(CB_Q, 3 * E_NATT);
    cb_wait_front(CB_MSK, 1);

    // 1. Scores S = Q @ K^T + SMASK -> CB_SS[0]
    cb_reserve_back(CB_SS, 1);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_Q, 1);
    for (uint32_t d = 0; d < E_HD; ++d) {
        mm_f<ATT_FID>(CB_Q, CB_Q, q_off + d, k_off + d, 0);
    }
    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK);
    mm_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK, CST_IDENT, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_SS, 0);
    tile_regs_release();
    cb_push_back(CB_SS, 1);
    cb_wait_front(CB_SS, 1);

    // 2. Row max -> CB_M[0]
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

    // 3. P = exp(S - m) -> CB_SS[0]
    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<false>();
    tile_regs_acquire();
    sub_tiles_bcast_cols(CB_SS, CB_M, 0, 0, 0);
    exp_tile<false>(0);
    tile_regs_commit();
    cb_pop_front(CB_SS, 1);
    cb_pop_front(CB_M, 1);
    cb_reserve_back(CB_SS, 1);
    tile_regs_wait();
    pack_to(0, CB_SS, 0);
    tile_regs_release();
    cb_push_back(CB_SS, 1);
    cb_wait_front(CB_SS, 1);

    // 4. O = (P @ V) / (P @ ONES) in ONE DST acquire!
    cb_reserve_back(CB_O16, E_HD);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SS, CB_Q);
    for (uint32_t d = 0; d < E_HD; ++d) {
        mm_f<ATT_FID>(CB_SS, CB_Q, 0, v_off + d, d);
    }
    mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
    mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, 0, CST_ONES, E_HD);
    frecip(E_HD);
    for (uint32_t d = 0; d < E_HD; ++d) {
        fmul(d, E_HD, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, E_HD);
    cb_pop_front(CB_SS, 1);
    cb_pop_front(CB_MSK, 1);
    cb_pop_front(CB_Q, 3 * E_NATT);
}

// Fused OutProj + bias + gated residual add (x += gate * out) + x^2 for Hub rstd!
MO_OS void run_o_res(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], E_D, T16);
    cb_point(CB_W8, o.a[OA_W], E_D, T8);
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);

    cb_wait_front(CB_IN0, E_D);
    cb_wait_front(CB_W8, E_D);
    cb_wait_front(CB_S16, 2);
    cb_wait_front(CB_XRES, 1);

    tile_regs_acquire();
    load(CB_S16, 0, 0);  // bias
    mm_block<1>(CB_IN0, CB_W8, E_D);
    load(CB_S16, 1, 6);  // gate
    fmul(0, 6, 0);
    load(CB_XRES, 0, 5);  // x_old
    fadd(0, 5, 0);        // x_new
    fmul(0, 0, 1);        // x_new^2
    tile_regs_commit();

    cb_pop_front(CB_XRES, 1);
    cb_pop_front(CB_IN0, E_D);
    cb_pop_front(CB_W8, E_D);
    cb_pop_front(CB_S16, 2);

    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(1, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_O32, 1);
}

// Cross-Attn Q projection + Q-RMSNorm(96) + Q-scale(1/sqrt(96))
MO_OS void run_cross_q(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], E_D, T16);
    cb_point(CB_W8, o.a[OA_W], E_D * E_HD, T8);
    cb_point(CB_S16, o.a[OA_S16], E_HD, T16);
    cb_point(CB_HEAD, o.a[OA_HEAD], E_HD, T16);
    cb_point(CB_D, o.a[OA_D], 2, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_O16, o.a[OA_O16], E_HD, T16);

    cb_wait_front(CB_IN0, E_D);
    cb_wait_front(CB_W8, E_D * E_HD);
    cb_wait_front(CB_S16, E_HD);

    tile_regs_acquire();
    for (uint32_t d = 0; d < E_HD; ++d) {
        load(CB_S16, d, d);
    }
    mm_block<E_HD>(CB_IN0, CB_W8, E_D);
    tile_regs_commit();
    cb_pop_front(CB_IN0, E_D);
    cb_pop_front(CB_W8, E_D * E_HD);
    cb_pop_front(CB_S16, E_HD);

    cb_reserve_back(CB_HEAD, E_HD);
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_HEAD, d);
    }
    tile_regs_release();
    cb_push_back(CB_HEAD, E_HD);
    cb_wait_front(CB_HEAD, E_HD);

    rms_rstd_cb(CB_HEAD, 0, E_HD, INV_HD, true);
    tile_regs_acquire();
    fpu_mul_init(CB_HEAD, CB_SCR);
    for (uint32_t d = 0; d < E_HD; ++d) {
        fpu_mul(CB_HEAD, CB_SCR, d, 0, d);
    }
    tile_regs_commit();
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_HEAD, E_HD);

    cb_reserve_back(CB_O16, E_HD);
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, E_HD);
}

MO_HOT void flash_part_cross(uint32_t t0, uint32_t n, uint32_t ss_addr) {
    constexpr uint32_t KV_V = PT * E_HD;
    cb_point(CB_SS, ss_addr, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_KV, d, (t0 + i) * E_HD + d, i);
        }
    }
    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK, CST_IDENT, t0 + i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_to(i, CB_SS, i);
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
    exp_tile_init<false>();
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        exp_tile<false>(i);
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

    // Fuse O = P @ V (DST 0..2, E_HD=3) AND l = P @ ONES (DST 3)
    cb_reserve_back(CB_OP, E_HD);
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SS, CB_KV);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_SS, CB_KV, i, KV_V + (t0 + i) * E_HD + d, d);
        }
    }
    mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CST_ONES, E_HD);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_OP, d);
    }
    pack_to(E_HD, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_OP, E_HD);
    cb_push_back(CB_PL, 1);
    cb_pop_front(CB_SS, n);
}

MO_HOT void merge_cross(uint32_t np) {
    cb_wait_front(CB_OP, np * E_HD);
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
        fexp(1 + i);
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
    for (uint32_t i = 0; i < np; ++i) {
        pack_to(1 + i, CB_D, i);
    }
    tile_regs_release();
    cb_push_back(CB_D, np);
    cb_wait_front(CB_D, np);

    cb_reserve_back(CB_O16, E_HD);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_D, CB_OP);
    for (uint32_t i = 0; i < np; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<MathFidelity::HiFi4>(CB_D, CB_OP, i, i * E_HD + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, E_HD);
    cb_pop_front(CB_D, np);
    cb_pop_front(CB_OP, np * E_HD);
    cb_pop_front(CB_PM, np);
    cb_pop_front(CB_PL, np);
}

MO_OS void run_cross_attn(const TOp& o) {
    constexpr uint32_t NP = ceil_div(PT, 8);
    cb_point(CB_Q, o.a[OA_Q], E_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * PT * E_HD, T16);
    cb_point(CB_MSK, o.a[OA_MSK], PT, T16);
    cb_point(CB_SS, o.a[OA_SS], 8, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 2 * NP, T32);
    cb_point(CB_OP, o.a[OA_OP], 2 * NP * E_HD, T16);
    cb_point(CB_PM, o.a[OA_PM], 2 * NP, T16);
    cb_point(CB_D, o.a[OA_D], NP, T32);
    cb_point(CB_O16, o.a[OA_O16], E_HD, T16);

    cb_wait_front(CB_Q, E_HD);
    cb_wait_front(CB_KV, 2 * PT * E_HD);
    cb_wait_front(CB_MSK, PT);
    for (uint32_t t0 = 0; t0 < PT; t0 += 8) {
        const uint32_t n = (PT - t0 < 8) ? (PT - t0) : 8;
        flash_part_cross(t0, n, o.a[OA_SS]);
    }
    merge_cross(NP);
    cb_pop_front(CB_Q, E_HD);
    cb_pop_front(CB_KV, 2 * PT * E_HD);
    cb_pop_front(CB_MSK, PT);
}

MO_OS void run_gu(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], E_D, T16);
    cb_point(CB_W8, o.a[OA_W], 2 * E_D, T8);
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_O16, o.a[OA_O16], 1, T16);

    cb_wait_front(CB_IN0, E_D);
    cb_wait_front(CB_W8, 2 * E_D);
    cb_wait_front(CB_S16, 2);

    tile_regs_acquire();
    load(CB_S16, 0, 0);  // b_up
    load(CB_S16, 1, 1);  // b_gate
    mm_block<2>(CB_IN0, CB_W8, E_D);
    silu_tile_init();
    silu_tile(1);
    fmul(0, 1, 0);
    tile_regs_commit();

    cb_pop_front(CB_IN0, E_D);
    cb_pop_front(CB_W8, 2 * E_D);
    cb_pop_front(CB_S16, 2);

    cb_reserve_back(CB_O16, 1);
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);
}

MO_OS void run_down_res(const TOp& o) {
    const uint32_t kg = o.arg0;
    cb_point(CB_IN0, o.a[OA_IN0], DOWN_K, T16);
    cb_point(CB_W8, o.a[OA_W], DOWN_K, T8);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);

    cb_wait_front(CB_IN0, DOWN_K);
    cb_wait_front(CB_W8, DOWN_K);
    if (kg == 0) {
        cb_point(CB_S16, o.a[OA_S16], 2, T16);
        cb_point(CB_PART, o.a[OA_PART], DOWN_KG - 1, T32);
        cb_wait_front(CB_S16, 2);
        cb_wait_front(CB_XRES, 1);
    }

    tile_regs_acquire();
    if (kg == 0) {
        load(CB_S16, 0, 0);  // b_down
    }
    mm_block<1>(CB_IN0, CB_W8, DOWN_K);

    if (kg == 0) {
        cb_wait_front(CB_PART, DOWN_KG - 1);
        for (uint32_t p = 0; p < DOWN_KG - 1; ++p) {
            load(CB_PART, p, 7);
            fadd(0, 7, 0);
        }
        load(CB_S16, 1, 6);  // gate_mlp
        fmul(0, 6, 0);
        load(CB_XRES, 0, 5);  // x_old
        fadd(0, 5, 0);        // x_new
        fmul(0, 0, 1);        // x_new^2
        tile_regs_commit();

        cb_pop_front(CB_PART, DOWN_KG - 1);
        cb_pop_front(CB_S16, 2);
        cb_pop_front(CB_XRES, 1);

        cb_reserve_back(CB_XRES, 1);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        pack_to(1, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
        cb_push_back(CB_O32, 1);
    } else {
        tile_regs_commit();
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
    }
    cb_pop_front(CB_IN0, DOWN_K);
    cb_pop_front(CB_W8, DOWN_K);
}

MO_OS void run_out(const TOp& o, uint32_t dt_bits) {
    cb_point(CB_IN0, o.a[OA_IN0], E_D, T16);
    cb_point(CB_W16, o.a[OA_W], E_D, T16);
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_S32, o.a[OA_S32], 1, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    cb_point(CB_O16, o.a[OA_O16], 1, T16);

    cb_wait_front(CB_IN0, E_D);
    cb_wait_front(CB_W16, E_D);
    cb_wait_front(CB_S16, 2);
    cb_wait_front(CB_S32, 1);

    tile_regs_acquire();
    load(CB_S16, 0, 0);  // b_out
    mm_block<1>(CB_IN0, CB_W16, E_D);
    load(CB_S16, 1, 6);  // ACT_MASK
    fmul(0, 6, 0);       // masked velocity
    fscale(0, dt_bits);
    load(CB_S32, 0, 1);  // x_curr
    fadd(0, 1, 0);       // x_next
    fmul(0, 6, 0);       // masked x_next
    tile_regs_commit();

    cb_reserve_back(CB_O32, 1);
    cb_reserve_back(CB_O16, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);
    cb_push_back(CB_O16, 1);

    cb_pop_front(CB_IN0, E_D);
    cb_pop_front(CB_W16, E_D);
    cb_pop_front(CB_S16, 2);
    cb_pop_front(CB_S32, 1);
}

MO_OS void dispatch(const TOp& o, uint32_t dt_bits) {
    switch (o.kind) {
        case K_PRECTX_MM: run_prectx_mm(o); break;
        case K_PRECTX_NORM: run_prectx_norm(o); break;
        case K_IN: run_in(o); break;
        case K_ADANORM: run_adanorm(o); break;
        case K_SELF_QKV: run_self_qkv(o); break;
        case K_SELF_ATTN: run_self_attn(o); break;
        case K_O_RES: run_o_res(o); break;
        case K_CROSS_Q: run_cross_q(o); break;
        case K_CROSS_ATTN: run_cross_attn(o); break;
        case K_GU: run_gu(o); break;
        case K_DOWN_RES: run_down_res(o); break;
        case K_OUT: run_out(o, dt_bits); break;
        case K_HUB_RSTD: run_hub_rstd(o); break;
        default: break;
    }
}

}  // namespace

void kernel_main() {
    const uint32_t lin = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N_BASE);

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
    // Drain CB_XRES on owner cores so Metal trace replay starts clean!
    if (lin < E_D) {
        cb_wait_front(CB_XRES, 1);
        cb_pop_front(CB_XRES, 1);
    }
    cb_pop_front(CB_CONST, CST_N_BASE);
}
