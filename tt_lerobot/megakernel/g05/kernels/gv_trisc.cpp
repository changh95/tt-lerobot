// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (G05_VISION) TRISC:
//   - PatchEmbed (bf16) + 24L Qwen3.5 Vision (bfp8, 2D axial RoPE, 1-pass FlashAttn N=8, GELU-tanh)
//   - Merger MLP (bf16, exact erf GELU -> VIS_OUT fp32)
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
#include "gv_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void g05_gelu_tanh_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0];
        sfpi::vFloat t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0);
        t1 = sfpi::setsgn(t1, 0);
        v_if(t0 > 4.25f) { t0 = 4.25f; }
        v_endif;
        v_if(t1 > 4.25f) { t1 = 4.25f; }
        v_endif;
        sfpi::vFloat q0 = t0 * -1.432145018e-05f + 3.306026920e-04f;
        sfpi::vFloat q1 = t1 * -1.432145018e-05f + 3.306026920e-04f;
        q0 = q0 * t0 + -3.156597493e-03f;
        q1 = q1 * t1 + -3.156597493e-03f;
        q0 = q0 * t0 + 1.561119035e-02f;
        q1 = q1 * t1 + 1.561119035e-02f;
        q0 = q0 * t0 + -3.921917826e-02f;
        q1 = q1 * t1 + -3.921917826e-02f;
        q0 = q0 * t0 + 3.103299625e-02f;
        q1 = q1 * t1 + 3.103299625e-02f;
        q0 = q0 * t0 + 4.830191657e-02f;
        q1 = q1 * t1 + 4.830191657e-02f;
        q0 = q0 * t0 + 5.249063484e-03f;
        q1 = q1 * t1 + 5.249063484e-03f;
        q0 = q0 * t0 + -3.992681503e-01f;
        q1 = q1 * t1 + -3.992681503e-01f;
        q0 = q0 * t0 + 4.999349117e-01f;
        q1 = q1 * t1 + 4.999349117e-01f;
        q0 = t0 * q0;
        q1 = t1 * q1;
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - q1;
        sfpi::dst_reg += 2;
    }
}
inline void g05_sfpu_nop_init() {}

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void g05_exp21_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat xlog2 = sfpi::dst_reg[0] * 1.4426950216293334961f + 127.f;
        xlog2 = sfpi::clamp(xlog2, 0.0f, 255.0f);
        sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
        sfpi::vInt ep = sfpi::exexp(z, sfpi::ExponentMode::Biased);
        sfpi::vFloat f =
            sfpi::convert<sfpi::vFloat>(sfpi::exman(z), sfpi::RoundMode::Nearest) * 1.1920928955078125e-07f;
        sfpi::vFloat q = f * 1.353495196e-02f + 5.200919136e-02f;
        q = q * f + 2.414447218e-01f;
        q = q * f + 6.930032969e-01f;
        q = q * f + 1.000002623e+00f;
        sfpi::dst_reg[0] = sfpi::setexp(q, ep);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

using namespace g05;
using namespace gv;

namespace {

constexpr uint32_t EPS_V = get_compile_time_arg_val(CT_EPS_V);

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

ALWI void fast_gelu_tanh_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::g05_sfpu_nop_init));
}
ALWI void fast_gelu_tanh(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_gelu_tanh_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::g05_sfpu_nop_init));
}
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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
G05_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
G05_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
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
    uint32_t kind, what, rpb, kt, piece, np, p0, epi, wbf16, w_slots;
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
    const bool is16 = (o.what == W_VQKV || o.what == W_VFC1 || o.what == W_MFC1);
    const uint32_t ocb = is16 ? CB_O16 : CB_O32;
    const uint32_t s16_n = (o.epi == E_BIAS_ROPE) ? (2 * (2 + 4 * rp)) : 16;

    cb_point(CB_IN0, o.a[OA_IN0], nq * rp * pc, T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * 2 * pc, o.wbf16 ? T16 : T8);
    cb_point(CB_S16, o.a[OA_S16], s16_n, T16);
    if (o.epi == E_RES_BIAS) {
        cb_point(CB_S32, o.a[OA_S32], 4 * rp, T32);
    }
    cb_point(ocb, o.a[is16 ? OA_O16 : OA_O32], 4 * rp, is16 ? T16 : T32);

    const uint32_t n32 = (o.epi == E_RES_BIAS) ? (2 * rp) : 0;
    for (uint32_t s = 0; s < o.np; ++s) {
        const uint32_t p = o.p0 + s;
        const bool do_rope = (o.epi == E_BIAS_ROPE && p < 32);
        const uint32_t n16 = (o.epi == E_POS) ? (2 * rp) : (do_rope ? (2 + 4 * rp) : 2);
        cb_wait_front(CB_S16, n16);
        if (n32) {
            cb_wait_front(CB_S32, n32);
        }
        tile_regs_acquire();
        if (o.epi == E_POS) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                copy_tile(CB_S16, i, i);
            }
        } else if (o.epi == E_RES_BIAS) {
            reconfig_data_format_srca(CB_S32);
            copy_init(CB_S32);
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                copy_tile(CB_S32, i, i);
            }
        } else {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                copy_tile(CB_S16, 0, 2 * r);
                copy_tile(CB_S16, 1, 2 * r + 1);
            }
        }
        mm_k(wcb, rp, kt, pc, nq, s == 0);
        if (o.epi == E_RES_BIAS) {
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 0, 2 * r);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 1, 2 * r + 1);
            }
        } else if (do_rope) {
            // Split-half 2D axial RoPE (rp <= 3 -> DST 6, 7 free!)
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t a = 2 * r, b = 2 * r + 1;
                const uint32_t base = 2 + 4 * r;
                load(CB_S16, base + 1, 6);  // sin0 (-sin)
                fmul(b, 6, 6);              // x1 * sin0
                load(CB_S16, base + 2, 7);  // cos1
                fmul(b, 7, b);              // x1 * cos1
                load(CB_S16, base + 3, 7);  // sin1 (+sin)
                fmul(a, 7, 7);              // x0 * sin1
                fadd(b, 7, b);              // out1
                load(CB_S16, base + 0, 7);  // cos0
                fmul(a, 7, a);              // x0 * cos0
                fadd(a, 6, a);              // out0
            }
        } else if (o.epi == E_BIAS_GELU_TANH) {
            fast_gelu_tanh_init();
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                fast_gelu_tanh(i);
            }
        } else if (o.epi == E_BIAS_GELU_EXACT) {
            gelu_tile_init<false>();
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                gelu_tile<false>(i);
            }
        }
        tile_regs_commit();
        cb_pop_front(CB_S16, n16);
        if (n32) {
            cb_pop_front(CB_S32, n32);
        }
        cb_reserve_back(ocb, 2 * rp);
        tile_regs_wait();
        pack_reconfig_data_format(ocb);
        for (uint32_t i = 0; i < 2 * rp; ++i) {
            pack_tile<true>(i, ocb, i);
        }
        tile_regs_release();
        cb_push_back(ocb, 2 * rp);
    }
    cb_pop_front(CB_IN0, rp * kt);
}

G05_HOT void run_norm(const TOp& o) {
    cb_point(CB_X32, o.a[OA_X32], 8, T32);
    cb_point(CB_O16, o.a[OA_O16], 8, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2 * NCG_V, T32);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);
    constexpr uint32_t INV_1024 = 0x3A800000u;     // exact 1.0f / 1024.0f
    constexpr uint32_t INV_1024_32 = 0x38000000u;  // exact 1.0f / (1024.0f * 32.0f)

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

    cb_wait_front(CB_R, 2 * NCG_V);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_V; ++g) {
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, 2 * g, CST_ONES, 0);
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, 2 * g + 1, CST_ONES, 1);
    }
    fscale(0, INV_1024);
    fscale(1, INV_1024_32);
    fmul(1, 1, 2);
    fsub(0, 2, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_V);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(CB_R, 2 * NCG_V);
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

// Single-pass exact FlashAttention over N = V_CAM_MT = 8 key tiles (ZERO chunking, ZERO merge!)
G05_HOT void run_attn(const TOp& o) {
    constexpr uint32_t N = V_CAM_MT;  // 8
    constexpr uint32_t KV_V = N * V_HD;
    cb_point(CB_Q, o.a[OA_Q], 4 * V_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * N * V_HD, T16);
    cb_point(CB_SS, o.a[OA_SS], N, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 1, T32);
    cb_point(CB_O16, o.a[OA_O16], 2 * V_HD, T16);

    cb_wait_front(CB_Q, 4 * V_HD);
    cb_wait_front(CB_KV, 2 * N * V_HD);
    for (uint32_t rr = 0; rr < 4; ++rr) {
        const uint32_t q_off = rr * V_HD;
        cb_reserve_back(CB_SS, N);
        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t d = 0; d < V_HD; ++d) {
                mm_f<ATT_FID>(CB_Q, CB_KV, q_off + d, i * V_HD + d, i);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SS);
        for (uint32_t i = 0; i < N; ++i) {
            pack_tile<true>(i, CB_SS, i);
        }
        tile_regs_release();
        cb_push_back(CB_SS, N);
        cb_wait_front(CB_SS, N);

        reconfig_data_format(CB_SS, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
        cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        for (uint32_t i = 0; i < N; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_M, 0);
        tile_regs_release();
        reduce_uninit(CB_SS);
        cb_push_back(CB_M, 1);
        cb_wait_front(CB_M, 1);

        reconfig_data_format(CB_SS, CB_M);
        sub_bcast_cols_init(CB_SS, CB_M);
        fast_exp_init();
        tile_regs_acquire();
        for (uint32_t i = 0; i < N; ++i) {
            sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
            fast_exp(i);
        }
        tile_regs_commit();
        cb_pop_front(CB_SS, N);
        cb_reserve_back(CB_SS, N);
        tile_regs_wait();
        pack_reconfig_data_format(CB_SS);
        for (uint32_t i = 0; i < N; ++i) {
            pack_tile<true>(i, CB_SS, i);
        }
        tile_regs_release();
        cb_push_back(CB_SS, N);
        cb_wait_front(CB_SS, N);
        cb_pop_front(CB_M, 1);

        // Fuse O = P @ V (DST 0, 1) + L = P @ ONES (DST 2) + O *= recip(L) in ONE DST acquire!
        cb_reserve_back(CB_O16, V_HD);
        tile_regs_acquire();
        reconfig_data_format(CB_KV, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE>(CB_SS, CB_KV, 0, 2, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, 2, 1, N)));
        for (uint32_t i = 0; i < N; ++i) {
            UNPACK((llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + i * V_HD, 2, 1, N)));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE>(0, 2, 1)));
        }
        mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
        for (uint32_t i = 0; i < N; ++i) {
            mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CST_ONES, 2);
        }
        frecip(2);
        fmul(0, 2, 0);
        fmul(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        pack_tile<true>(0, CB_O16, 0);
        pack_tile<true>(1, CB_O16, 1);
        tile_regs_release();
        cb_push_back(CB_O16, V_HD);
        cb_pop_front(CB_SS, N);
    }
    cb_pop_front(CB_Q, 4 * V_HD);
    cb_pop_front(CB_KV, 2 * N * V_HD);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_BASIC_N);
    TOp o;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        read_opd(o);
        switch (o.kind) {
            case K_MM: run_mm(o); break;
            case K_NORM: run_norm(o); break;
            case K_ATTN: run_attn(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_CONST, CST_BASIC_N);
}
