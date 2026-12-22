// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (G05_PREFIX) TRISC:
//   - Proprio MLP (exact GELU + LayerNorm)
//   - 24L Hybrid Qwen3.5 VLM:
//       * RMSNorm (+ GDN padding mask)
//       * 18 GatedDeltaNet layers: causal conv1d (shift matrices S1..3/T1..3) + SiLU + L2-norm +
//         chunked gated delta rule using Blackhole SFPU triangle_solve_tile<DataFormat::Float32> +
//         L1-resident [128, 128] FP32 recurrent state + fused Qwen3_5RMSNormGated
//       * 6 Full-Attention layers: QK-norm + partial M-RoPE (first 64/256 dims) + 1-pass causal
//         FlashAttention (PT <= 8) + fused sigmoid(gate)
//       * SwiGLU MLP + residual projections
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

#ifdef G05_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(G05_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi3;
#endif
#ifdef G05_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(G05_ATT_FID);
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
G05_NOINL void fexp(uint32_t a) {
    exp_tile_init<false>();
    exp_tile<false>(a);
}
G05_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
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

G05_NOINL void mm_k(uint32_t wcb, uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(wcb, CB_IN0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, wcb, 0, 2, rp)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, wcb, 0, 2, rp, kt)));
    const uint32_t pt = 2 * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(CB_IN0, rp * pc * (q + 1));
        }
        cb_wait_front(wcb, pt);
        for (uint32_t k = 0; k < pc; ++k) {
            UNPACK((llk_unpack_AB_matmul(CB_IN0, wcb, q * pc + k, 2 * k, 2, rp, kt)));
            MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, 2, rp)));
        }
        cb_pop_front(wcb, pt);
    }
}

struct TOp {
    uint32_t kind, what, layer, rpb, kt, piece, np, p0, epi, wbf16, w_slots, arg0, arg1;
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
    const bool is16 = (o.what == W_GDN_IN || o.what == W_GDN_AB || o.what == W_FQKV || o.what == W_FQKV_LAST ||
                       o.what == W_VGU);
    const uint32_t ocb = is16 ? CB_O16 : CB_O32;
    const uint32_t n16 = (o.epi == E_BIAS || o.epi == E_BIAS_GELU_EXACT) ? 2 : 0;
    const uint32_t n32 = (o.epi == E_RES) ? (2 * rp) : 0;

    cb_point(CB_IN0, o.a[OA_IN0], nq * rp * pc, T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * 2 * pc, o.wbf16 ? T16 : T8);
    if (n16) {
        cb_point(CB_S16, o.a[OA_S16], 16, T16);
    }
    if (n32) {
        cb_point(CB_S32, o.a[OA_S32], 4 * rp, T32);
    }
    cb_point(ocb, o.a[is16 ? OA_O16 : OA_O32], 4 * rp, is16 ? T16 : T32);

    for (uint32_t s = 0; s < o.np; ++s) {
        if (n16) {
            cb_wait_front(CB_S16, n16);
        }
        if (n32) {
            cb_wait_front(CB_S32, n32);
        }
        tile_regs_acquire();
        if (n16) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                copy_tile(CB_S16, 0, 2 * r);
                copy_tile(CB_S16, 1, 2 * r + 1);
            }
        } else if (n32) {
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                load(CB_S32, i, i);
            }
        }
        mm_k(wcb, rp, kt, pc, nq, s == 0);
        if (o.epi == E_SWIGLU) {
            silu_tile_init();
            for (uint32_t r = 0; r < rp; ++r) {
                silu_tile(2 * r + 1);
            }
            for (uint32_t r = 0; r < rp; ++r) {
                fmul(2 * r, 2 * r + 1, 2 * r);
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
        if (n32) {
            cb_pop_front(CB_S32, n32);
        }
        const uint32_t nout = (o.epi == E_SWIGLU) ? rp : (2 * rp);
        cb_reserve_back(ocb, nout);
        tile_regs_wait();
        if (o.epi == E_SWIGLU) {
            for (uint32_t r = 0; r < rp; ++r) {
                pack_to(2 * r, ocb, r);
            }
        } else {
            for (uint32_t i = 0; i < nout; ++i) {
                pack_to(i, ocb, i);
            }
        }
        tile_regs_release();
        cb_push_back(ocb, nout);
    }
    cb_pop_front(CB_IN0, rp * kt);
}

G05_HOT void run_rms(const TOp& o) {
    constexpr uint32_t INV_2048 = 0x3A000000u;  // exact 1.0f / 2048.0f
    const bool apply_mask = (o.arg0 != 0);
    cb_point(CB_X32, o.a[OA_X32], 8, T32);
    cb_point(CB_O16, o.a[OA_O16], 8, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG_P, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    if (apply_mask) {
        cb_point(CB_MSK, o.a[OA_MSK], 1, T16);
    }

    cb_wait_front(CB_X32, 8);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < 8; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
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
    mm_init_f<MathFidelity::HiFi4>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_P; ++g) {
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, g, CST_ONES, 0);
    }
    fscale(0, INV_2048);
    fadd_scalar(0, EPS_RMS);
    rsqrt_tile_init();
    rsqrt_tile(0);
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
        fpu_mul_init(CB_X32, CB_SCR);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_mul(CB_X32, CB_SCR, k0 + j, 0, j);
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
    cb_pop_front(CB_X32, 8);
}

G05_HOT void run_ln(const TOp& o) {
    constexpr uint32_t INV_2048 = 0x3A000000u;     // 1/2048
    constexpr uint32_t INV_2048_32 = 0x37800000u;  // 1/(2048*32)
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
    mm_init_f<MathFidelity::HiFi4>(CB_X32, CB_CONST);
    for (uint32_t k = 0; k < 8; ++k) {
        mm_f<MathFidelity::HiFi4>(CB_X32, CB_CONST, k, CST_ONES, 1);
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
    mm_init_f<MathFidelity::HiFi4>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_P; ++g) {
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, 2 * g, CST_ONES, 0);
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, 2 * g + 1, CST_ONES, 1);
    }
    fscale(0, INV_2048);
    fscale(1, INV_2048_32);
    fmul(1, 1, 2);
    fsub(0, 2, 0);
    fadd_scalar(0, EPS_PLN);
    rsqrt_tile_init();
    rsqrt_tile(0);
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
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            cb_reserve_back(CB_O16, 1);
            pack_to(j, CB_O16, 0);
            cb_push_back(CB_O16, 1);
        }
        tile_regs_release();
    }
    cb_pop_front(CB_SCR, 2);
    cb_pop_front(CB_X32, 8);
}

// Qwen3_5RMSNorm(256) + Partial M-RoPE on first 64 dims (tiles 0 and 1 of 8)!
G05_HOT void run_qknorm(const TOp& o) {
    constexpr uint32_t INV_256 = 0x3B800000u;  // exact 1.0f / 256.0f
    cb_point(CB_Q, o.a[OA_Q], P_HD, T16);
    cb_point(CB_S16, o.a[OA_S16], P_HD + 4, T16);
    cb_point(CB_IR, o.a[OA_IR], 1, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_O16, o.a[OA_O16], P_HD, T16);

    cb_wait_front(CB_Q, P_HD);
    cb_wait_front(CB_S16, P_HD + 4);

    // 1. Compute rstd over all 8 tiles (256 dims)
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
    mm_init_f<MathFidelity::HiFi4>(CB_IR, CB_CONST);
    mm_f<MathFidelity::HiFi4>(CB_IR, CB_CONST, 0, CST_ONES, 0);
    fscale(0, INV_256);
    fadd_scalar(0, EPS_RMS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(CB_IR, 1);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    // 2. First 4 tiles (0..3): multiply by rstd * weight, AND apply split-half M-RoPE on tiles 0 & 1!
    tile_regs_acquire();
    fpu_mul_init(CB_Q, CB_SCR);
    for (uint32_t d = 0; d < 4; ++d) {
        fpu_mul(CB_Q, CB_SCR, d, 0, d);
    }
    for (uint32_t d = 0; d < 4; ++d) {
        load(CB_S16, d, 6);
        fmul(d, 6, d);
    }
    // Split-half RoPE on DST[0] and DST[1] (DST[6], DST[7] free!)
    load(CB_S16, P_HD + 1, 6);  // sin0 (-sin)
    fmul(1, 6, 6);              // x1 * sin0
    load(CB_S16, P_HD + 2, 7);  // cos1
    fmul(1, 7, 1);              // x1 * cos1
    load(CB_S16, P_HD + 3, 7);  // sin1 (+sin)
    fmul(0, 7, 7);              // x0 * sin1
    fadd(1, 7, 1);              // out1
    load(CB_S16, P_HD + 0, 7);  // cos0
    fmul(0, 7, 0);              // x0 * cos0
    fadd(0, 6, 0);              // out0
    tile_regs_commit();
    cb_reserve_back(CB_O16, 4);
    tile_regs_wait();
    for (uint32_t d = 0; d < 4; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, 4);

    // 3. Last 4 tiles (4..7): unrotated pass-through after rstd * weight
    tile_regs_acquire();
    fpu_mul_init(CB_Q, CB_SCR);
    for (uint32_t d = 0; d < 4; ++d) {
        fpu_mul(CB_Q, CB_SCR, 4 + d, 0, d);
    }
    for (uint32_t d = 0; d < 4; ++d) {
        load(CB_S16, 4 + d, 6);
        fmul(d, 6, d);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O16, 4);
    tile_regs_wait();
    for (uint32_t d = 0; d < 4; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, 4);

    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_Q, P_HD);
    cb_pop_front(CB_S16, P_HD + 4);
}

// Single-pass causal FlashAttention (PT <= 8) + fused `* sigmoid(gate)`!
G05_HOT void run_fattn(const TOp& o) {
    constexpr uint32_t KV_V = PT * P_HD;
    cb_point(CB_Q, o.a[OA_Q], 2 * P_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * PT * P_HD, T16);
    cb_point(CB_MSK, o.a[OA_MSK], PT, T16);
    cb_point(CB_SS, o.a[OA_SS], PT, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 1, T32);
    cb_point(CB_O16, o.a[OA_O16], P_HD, T16);

    cb_wait_front(CB_Q, 2 * P_HD);
    cb_wait_front(CB_KV, 2 * PT * P_HD);
    cb_wait_front(CB_MSK, PT);

    // 1. S = Q @ K^T + mask (PT <= 8 tiles!)
    cb_reserve_back(CB_SS, PT);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
    for (uint32_t i = 0; i < PT; ++i) {
        for (uint32_t d = 0; d < P_HD; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_KV, d, i * P_HD + d, i);
        }
    }
    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK);
    for (uint32_t i = 0; i < PT; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK, CST_IDENT, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < PT; ++i) {
        pack_to(i, CB_SS, i);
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
    exp_tile_init<false>();
    tile_regs_acquire();
    for (uint32_t i = 0; i < PT; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        exp_tile<false>(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, PT);
    cb_reserve_back(CB_SS, PT);
    tile_regs_wait();
    for (uint32_t i = 0; i < PT; ++i) {
        pack_to(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, PT);
    cb_wait_front(CB_SS, PT);
    cb_pop_front(CB_M, 1);

    // 4. L = 1 / rowsum(P)
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
    for (uint32_t i = 0; i < PT; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    frecip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);
    cb_wait_front(CB_PL, 1);

    // 5. O = (P @ V) * (1/L) * sigmoid(Gate) in 2 halves of 4 tiles (HD = 8)
    for (uint32_t d0 = 0; d0 < P_HD; d0 += 4) {
        cb_reserve_back(CB_O16, 4);
        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_SS, CB_KV);
        for (uint32_t i = 0; i < PT; ++i) {
            for (uint32_t j = 0; j < 4; ++j) {
                mm_f<ATT_FID>(CB_SS, CB_KV, i, KV_V + i * P_HD + d0 + j, j);
            }
        }
        load(CB_PL, 0, 4);
        for (uint32_t j = 0; j < 4; ++j) {
            fmul(j, 4, j);
        }
        // Load Gate[d0..d0+3] into DST[4..7], sigmoid, multiply!
        for (uint32_t j = 0; j < 4; ++j) {
            load(CB_Q, P_HD + d0 + j, 4 + j);
        }
        sigmoid_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            sigmoid_tile(4 + j);
        }
        for (uint32_t j = 0; j < 4; ++j) {
            fmul(j, 4 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            pack_to(j, CB_O16, j);
        }
        tile_regs_release();
        cb_push_back(CB_O16, 4);
    }

    cb_pop_front(CB_PL, 1);
    cb_pop_front(CB_SS, PT);
    cb_pop_front(CB_Q, 2 * P_HD);
    cb_pop_front(CB_KV, 2 * PT * P_HD);
    cb_pop_front(CB_MSK, PT);
}

// GatedDeltaNet Causal Conv1d (k=4 via S1..3/T1..3 shift matrices) + SiLU + L2-norm (Q, K) + q_scale (Q)
G05_HOT void run_gdn_conv(const TOp& o) {
    constexpr uint32_t Q_SCALE_BITS = 0x3DB504F3u;  // 1.0f / sqrt(128.0f) = 0.0883883476f
    const uint32_t comp = o.arg0;  // 0=Q, 1=K, 2=V
    const bool do_l2 = (comp != 2);

    cb_point(CB_Q, o.a[OA_Q], PT * GDN_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 4 * GDN_HD, T16);
    cb_point(CB_G_F0, o.a[OA_G0], GDN_HD, T32);
    cb_point(CB_IR, o.a[OA_IR], 1, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 1, T32);
    cb_point(CB_O32, o.a[OA_O32], 2 * GDN_HD, T32);

    cb_wait_front(CB_Q, PT * GDN_HD);
    cb_wait_front(CB_KV, 4 * GDN_HD);

    for (uint32_t t = 0; t < PT; ++t) {
        const uint32_t dst_cb = do_l2 ? CB_G_F0 : CB_O32;
        cb_reserve_back(dst_cb, GDN_HD);
        for (uint32_t d = 0; d < GDN_HD; ++d) {
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_Q);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_Q, CST_S1, t * GDN_HD + d, 1);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_Q, CST_S2, t * GDN_HD + d, 2);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_Q, CST_S3, t * GDN_HD + d, 3);
            if (t > 0) {
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_Q, CST_T1, (t - 1) * GDN_HD + d, 1);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_Q, CST_T2, (t - 1) * GDN_HD + d, 2);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_Q, CST_T3, (t - 1) * GDN_HD + d, 3);
            }
            load(CB_Q, t * GDN_HD + d, 0);
            load(CB_KV, 0 * GDN_HD + d, 4);
            fmul(0, 4, 0);
            load(CB_KV, 1 * GDN_HD + d, 4);
            fmul(1, 4, 1);
            fadd(0, 1, 0);
            load(CB_KV, 2 * GDN_HD + d, 4);
            fmul(2, 4, 2);
            fadd(0, 2, 0);
            load(CB_KV, 3 * GDN_HD + d, 4);
            fmul(3, 4, 3);
            fadd(0, 3, 0);
            silu_tile_init();
            silu_tile(0);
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

            cb_reserve_back(CB_SCR, 1);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_IR, CB_CONST);
            mm_f<MathFidelity::HiFi4>(CB_IR, CB_CONST, 0, CST_ONES, 0);
            fadd_scalar(0, EPS_RMS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            if (comp == 0) {
                fscale(0, Q_SCALE_BITS);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_SCR, 0);
            tile_regs_release();
            cb_push_back(CB_SCR, 1);
            cb_wait_front(CB_SCR, 1);
            cb_pop_front(CB_IR, 1);

            cb_reserve_back(CB_O32, GDN_HD);
            tile_regs_acquire();
            fpu_mul_init(CB_G_F0, CB_SCR);
            for (uint32_t d = 0; d < GDN_HD; ++d) {
                fpu_mul(CB_G_F0, CB_SCR, d, 0, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < GDN_HD; ++d) {
                pack_to(d, CB_O32, d);
            }
            tile_regs_release();
            cb_push_back(CB_O32, GDN_HD);
            cb_pop_front(CB_SCR, 1);
            cb_pop_front(CB_G_F0, GDN_HD);
        }
    }
    cb_pop_front(CB_Q, PT * GDN_HD);
    cb_pop_front(CB_KV, 4 * GDN_HD);
}

// GatedDeltaNet Chunked Delta Rule (chunk=32, 16 heads parallel) + Fused Qwen3_5RMSNormGated
// STRICT immutable producer->consumer CBs, ZERO mid-op cb_point!
G05_HOT void run_gdn_scan(const TOp& o) {
    constexpr uint32_t ONE_F32 = 0x3F800000u;
    constexpr uint32_t NEG_ONE_F32 = 0xBF800000u;
    constexpr uint32_t TWENTY_F32 = 0x41A00000u;
    constexpr uint32_t INV_128 = 0x3C000000u;
    const uint32_t neg_a_bits = o.arg0;
    const uint32_t dt_bias_bits = o.arg1;

    // Group 1 (NCRISC -> TRISC0):
    cb_point(CB_G_IN, o.a[OA_GIN], 12, T32);      // Q(0..3), K(4..7), V(8..11)
    cb_point(CB_S16, o.a[OA_S16], 2, T16);        // A_i(0), B_i(1)
    cb_point(CB_Q, o.a[OA_Q], 4, T16);            // norm_w(0..3)
    cb_point(CB_KV, o.a[OA_KV], 4, T16);          // Z_i(0..3)
    // Group 2 (TRISC2 -> BRISC):
    cb_point(CB_O16, o.a[OA_O16], 2 * GDN_HD, T16);
    // Group 3 (STRICTLY TRISC2 -> TRISC0):
    cb_point(CB_G_F0, o.a[OA_G0], 32, T32);       // S ping-pong FIFO (2 x 16 fp32)
    cb_point(CB_G_F1, o.a[OA_G1], 4, T32);        // K_beta[4] (step 5-6) then v_new[4] (step 9)
    cb_point(CB_G_F2, o.a[OA_G2], 4, T32);        // Q_dec[4]
    cb_point(CB_G_F3, o.a[OA_G3], 7, T32);        // scalars[7]: decay(0), beta(1), cum_d(2), exp_cum(3), chunk_d(4), exp_end_m_c(5), intra(6)
    cb_point(CB_G_F4, o.a[OA_G4], 4, T32);        // K_dec^T[4]
    cb_point(CB_G_F5, o.a[OA_G5], 4, T32);        // neg_KCD[4]
    cb_point(CB_G_L, o.a[OA_GL], 1, T32);         // ut_system L[1]
    cb_point(CB_G_U0, o.a[OA_GU0], 10, T32);      // cum_d(0), pw(1), V_beta(2..5), dec_KB(6..9)
    cb_point(CB_PL, o.a[OA_PL], 4, T32);          // new_values[4]
    cb_point(CB_SCR, o.a[OA_SCR], 4, T32);        // out[4]
    cb_point(CB_IR, o.a[OA_IR], 1, T32);          // RMSNormGated sq_sum[1]
    cb_point(CB_IRS, o.a[OA_IRS], 1, T32);        // RMSNormGated rstd[1]

    cb_wait_front(CB_Q, 4);  // norm_w stays resident across all PT chunks

    for (uint32_t i = 0; i < PT; ++i) {
        cb_wait_front(CB_G_IN, 12);
        cb_wait_front(CB_S16, 2);
        cb_wait_front(CB_KV, 4);

        // ---- 1. decay_i -> sc[0], beta_i -> sc[1]
        cb_reserve_back(CB_G_F3, 2);
        tile_regs_acquire();
        load(CB_S16, 0, 0);
        fadd_scalar(0, dt_bias_bits);
        softplus_tile_init();
        softplus_tile(0, ONE_F32, ONE_F32, TWENTY_F32);
        fscale(0, neg_a_bits);
        load(CB_S16, 1, 1);
        sigmoid_tile_init();
        sigmoid_tile(1);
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
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_G_F3);
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_G_F3, CST_L_ONES, 0, 0);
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
        exp_tile_init<false>();
        exp_tile<false>(2);
        exp_tile<false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_G_F3, 0);
        pack_to(2, CB_G_U0, 0);
        tile_regs_release();
        cb_push_back(CB_G_F3, 1);
        cb_push_back(CB_G_U0, 1);
        cb_wait_front(CB_G_F3, 4);
        cb_wait_front(CB_G_U0, 2);

        // ---- 4. chunk_decay -> sc[4]; exp_end_minus_cum -> sc[5]
        cb_reserve_back(CB_G_F3, 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_G_F3);
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_G_F3, CST_LAST_ROW, 2, 0);
        load(CB_G_U0, 0, 1);
        fsub(0, 1, 1);
        exp_tile_init<false>();
        exp_tile<false>(0);
        exp_tile<false>(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_G_F3, 0);
        pack_to(1, CB_G_F3, 1);
        tile_regs_release();
        cb_push_back(CB_G_F3, 2);
        cb_wait_front(CB_G_F3, 6);

        // ---- 5. V_beta -> u0[2..5], K_beta -> CB_G_F1, dec_KB -> u0[6..9]
        cb_reserve_back(CB_G_U0, 4);
        tile_regs_acquire();
        fpu_mul_init(CB_G_IN, CB_G_F3);
        for (uint32_t d = 0; d < 4; ++d) {
            fpu_mul(CB_G_IN, CB_G_F3, 8 + d, 1, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_to(d, CB_G_U0, d);
        }
        tile_regs_release();
        cb_push_back(CB_G_U0, 4);

        cb_reserve_back(CB_G_F1, 4);
        tile_regs_acquire();
        fpu_mul_init(CB_G_IN, CB_G_F3);
        for (uint32_t d = 0; d < 4; ++d) {
            fpu_mul(CB_G_IN, CB_G_F3, 4 + d, 1, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_to(d, CB_G_F1, d);
        }
        tile_regs_release();
        cb_push_back(CB_G_F1, 4);
        cb_wait_front(CB_G_F1, 4);

        cb_reserve_back(CB_G_U0, 4);
        tile_regs_acquire();
        fpu_mul_init(CB_G_F1, CB_G_F3);
        for (uint32_t d = 0; d < 4; ++d) {
            fpu_mul(CB_G_F1, CB_G_F3, d, 3, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_to(d, CB_G_U0, d);
        }
        tile_regs_release();
        cb_push_back(CB_G_U0, 4);
        cb_wait_front(CB_G_U0, 10);

        // ---- 6. ut_system -> CB_G_L; intra -> sc[6]
        cb_reserve_back(CB_G_L, 1);
        cb_reserve_back(CB_G_F3, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_G_F1, CB_G_IN, 1);
        for (uint32_t d = 0; d < 4; ++d) {
            mm_f<MathFidelity::HiFi4>(CB_G_F1, CB_G_IN, d, 4 + d, 0);
        }
        mm_init_f<MathFidelity::HiFi4>(CB_G_IN, CB_G_IN, 1);
        for (uint32_t d = 0; d < 4; ++d) {
            mm_f<MathFidelity::HiFi4>(CB_G_IN, CB_G_IN, d, 4 + d, 1);
        }
        load(CB_G_U0, 1, 2);
        fmul(0, 2, 0);
        fmul(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_G_L, 0);
        pack_to(1, CB_G_F3, 0);
        tile_regs_release();
        cb_push_back(CB_G_L, 1);
        cb_push_back(CB_G_F3, 1);
        cb_wait_front(CB_G_L, 1);
        cb_wait_front(CB_G_F3, 7);
        cb_pop_front(CB_G_F1, 4);  // K_beta done! CB_G_F1 is now empty for v_new!

        // ---- 7. Q_dec -> CB_G_F2; K_dec^T -> CB_G_F4 (if i + 1 < PT)
        cb_reserve_back(CB_G_F2, 4);
        tile_regs_acquire();
        fpu_mul_init(CB_G_IN, CB_G_F3);
        for (uint32_t d = 0; d < 4; ++d) {
            fpu_mul(CB_G_IN, CB_G_F3, d, 3, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_to(d, CB_G_F2, d);
        }
        tile_regs_release();
        cb_push_back(CB_G_F2, 4);
        cb_wait_front(CB_G_F2, 4);

        if (i + 1 < PT) {
            cb_reserve_back(CB_G_F4, 4);
            tile_regs_acquire();
            fpu_mul_init(CB_G_IN, CB_G_F3);
            for (uint32_t d = 0; d < 4; ++d) {
                fpu_mul(CB_G_IN, CB_G_F3, 4 + d, 5, d);
            }
            transpose_dest_init<true>();
            for (uint32_t d = 0; d < 4; ++d) {
                transpose_dest<true>(d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < 4; ++d) {
                pack_to(d, CB_G_F4, d);
            }
            tile_regs_release();
            cb_push_back(CB_G_F4, 4);
            cb_wait_front(CB_G_F4, 4);
        }
        cb_pop_front(CB_G_IN, 12);

        // ---- 8. SFPU Forward-Substitution Triangular Solve:
        //   new_values -> CB_PL; neg_KCD -> CB_G_F5
        cb_reserve_back(CB_PL, 4);
        for (uint32_t d = 0; d < 4; ++d) {
            tile_regs_acquire();
            load(CB_G_U0, 2 + d, 0);
            triangle_solve_tile_init();
            triangle_solve_tile<DataFormat::Float32>(CB_G_L, 0, 0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(1, CB_PL, d);
            tile_regs_release();
        }
        cb_push_back(CB_PL, 4);
        cb_wait_front(CB_PL, 4);

        cb_reserve_back(CB_G_F5, 4);
        for (uint32_t d = 0; d < 4; ++d) {
            tile_regs_acquire();
            load(CB_G_U0, 6 + d, 0);
            triangle_solve_tile_init();
            triangle_solve_tile<DataFormat::Float32>(CB_G_L, 0, 0, 1);
            fscale(1, NEG_ONE_F32);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(1, CB_G_F5, d);
            tile_regs_release();
        }
        cb_push_back(CB_G_F5, 4);
        cb_wait_front(CB_G_F5, 4);
        cb_pop_front(CB_G_L, 1);
        cb_pop_front(CB_G_U0, 10);

        // ---- 9. Recurrent Scan on ping-pong FIFO CB_G_F0 (32t = 2 x 16t S):
        if (i > 0) {
            cb_wait_front(CB_G_F0, 16);
        }
        //   9a. v_new = new_values + neg_KCD @ S_cur -> CB_G_F1
        cb_reserve_back(CB_G_F1, 4);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) {
            load(CB_PL, c, c);
        }
        if (i > 0) {
            mm_init_f<MathFidelity::HiFi4>(CB_G_F5, CB_G_F0);
            for (uint32_t c = 0; c < 4; ++c) {
                for (uint32_t k = 0; k < 4; ++k) {
                    mm_f<MathFidelity::HiFi4>(CB_G_F5, CB_G_F0, k, k * 4 + c, c);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; ++c) {
            pack_to(c, CB_G_F1, c);
        }
        tile_regs_release();
        cb_push_back(CB_G_F1, 4);
        cb_wait_front(CB_G_F1, 4);
        cb_pop_front(CB_PL, 4);
        cb_pop_front(CB_G_F5, 4);

        //   9b. out = Q_dec @ S_cur + intra @ v_new -> CB_SCR
        cb_reserve_back(CB_SCR, 4);
        tile_regs_acquire();
        if (i > 0) {
            mm_init_f<MathFidelity::HiFi4>(CB_G_F2, CB_G_F0);
            for (uint32_t c = 0; c < 4; ++c) {
                for (uint32_t k = 0; k < 4; ++k) {
                    mm_f<MathFidelity::HiFi4>(CB_G_F2, CB_G_F0, k, k * 4 + c, c);
                }
            }
        }
        mm_init_f<MathFidelity::HiFi4>(CB_G_F3, CB_G_F1);
        for (uint32_t c = 0; c < 4; ++c) {
            mm_f<MathFidelity::HiFi4>(CB_G_F3, CB_G_F1, 6, c, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; ++c) {
            pack_to(c, CB_SCR, c);
        }
        tile_regs_release();
        cb_push_back(CB_SCR, 4);
        cb_wait_front(CB_SCR, 4);
        cb_pop_front(CB_G_F2, 4);

        //   9c. S_nxt = S_cur * chunk_decay + K_dec^T @ v_new -> push 16 onto CB_G_F0!
        if (i + 1 < PT) {
            cb_reserve_back(CB_G_F0, 16);
            for (uint32_t r = 0; r < 4; ++r) {
                tile_regs_acquire();
                if (i > 0) {
                    fpu_mul_init(CB_G_F0, CB_G_F3);
                    for (uint32_t c = 0; c < 4; ++c) {
                        fpu_mul(CB_G_F0, CB_G_F3, r * 4 + c, 4, c);
                    }
                }
                mm_init_f<MathFidelity::HiFi4>(CB_G_F4, CB_G_F1);
                for (uint32_t c = 0; c < 4; ++c) {
                    mm_f<MathFidelity::HiFi4>(CB_G_F4, CB_G_F1, r, c, c);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < 4; ++c) {
                    pack_to(c, CB_G_F0, r * 4 + c);
                }
                tile_regs_release();
            }
            cb_push_back(CB_G_F0, 16);
            cb_pop_front(CB_G_F4, 4);
        }
        if (i > 0) {
            cb_pop_front(CB_G_F0, 16);
        }
        cb_pop_front(CB_G_F1, 4);
        cb_pop_front(CB_G_F3, 7);

        // ---- 10. Fused Qwen3_5RMSNormGated(out[0..3], Z_i[0..3]) -> CB_O16!
        cb_reserve_back(CB_IR, 1);
        tile_regs_acquire();
        mul_acc_init(CB_SCR, CB_SCR);
        for (uint32_t d = 0; d < 4; ++d) {
            mul_acc(CB_SCR, CB_SCR, d, d, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_IR, 0);
        tile_regs_release();
        cb_push_back(CB_IR, 1);
        cb_wait_front(CB_IR, 1);

        cb_reserve_back(CB_IRS, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_IR, CB_CONST);
        mm_f<MathFidelity::HiFi4>(CB_IR, CB_CONST, 0, CST_ONES, 0);
        fscale(0, INV_128);
        fadd_scalar(0, EPS_RMS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_IRS, 0);
        tile_regs_release();
        cb_push_back(CB_IRS, 1);
        cb_wait_front(CB_IRS, 1);
        cb_pop_front(CB_IR, 1);

        cb_reserve_back(CB_O16, 4);
        tile_regs_acquire();
        fpu_mul_init(CB_SCR, CB_IRS);
        for (uint32_t d = 0; d < 4; ++d) {
            fpu_mul(CB_SCR, CB_IRS, d, 0, d);
        }
        for (uint32_t d = 0; d < 4; ++d) {
            load(CB_Q, d, 4);   // norm_w[d]
            fmul(d, 4, d);
            load(CB_KV, d, 5);  // Z_i[d]
            silu_tile_init();
            silu_tile(5);
            fmul(d, 5, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_to(d, CB_O16, d);
        }
        tile_regs_release();
        cb_push_back(CB_O16, 4);

        cb_pop_front(CB_IRS, 1);
        cb_pop_front(CB_SCR, 4);
        cb_pop_front(CB_KV, 4);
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
