// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (DM05_VISION) TRISC:
//   27L SigLIP-1152 + PostLN (affine) + 2x2 AvgPool (P_TOP/P_BOT matmul) + mm_soft_emb_norm + mm_proj.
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
#include "dv_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void dm_gelu_fast() {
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
inline void dm_gelu_fast_init() {}

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void dm_exp21_fast() {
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

using namespace dm05;
using namespace dv;

namespace {

constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
constexpr uint32_t EPS_S = get_compile_time_arg_val(CT_EPS_S);
constexpr uint32_t INV_SD = get_compile_time_arg_val(CT_INV_SD);
constexpr uint32_t INV_SD32 = get_compile_time_arg_val(CT_INV_SD32);

#ifdef DM05_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(DM05_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi3;
#endif
#ifdef DM05_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(DM05_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi3;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::dm_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dm_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::dm_gelu_fast_init)); }
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dm_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

DM_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
DM_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
DM_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
DM_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
DM_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
DM_NOINL void fexp(uint32_t a) {
    exp_tile_init<false>();
    exp_tile<false>(a);
}
DM_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
DM_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
DM_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

DM_NOINL void mm_k(uint32_t wcb, uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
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
    uint32_t kind, what, mode, rpb, kt, piece, np, p0, epi, wbf16, w_slots, nitems;
    uint32_t a[OA_N];
};

DM_OS void read_opd(TOp& o) {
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

DM_OS void mm_r(const TOp& o) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc;
    const uint32_t n16 = (o.epi == E_POS) ? 2 * rp : (o.epi == E_NONE ? 0 : 2);
    const uint32_t n32 = (o.epi == E_RES_BIAS) ? 2 * rp : 0;
    const bool is16 = (o.what == W_SQKV || o.what == W_SFC1 || o.what == W_PROJ);
    const uint32_t ocb = is16 ? CB_O16 : CB_O32;
    for (uint32_t s = 0; s < o.np; ++s) {
        if (n16) {
            cb_wait_front(CB_S16, n16);
        }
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
        } else if (o.epi == E_BIAS || o.epi == E_BIAS_GELU) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                copy_tile(CB_S16, 0, 2 * r);
                copy_tile(CB_S16, 1, 2 * r + 1);
            }
        } else if (o.epi == E_RES_BIAS) {
            reconfig_data_format_srca(CB_S32);
            copy_init(CB_S32);
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                copy_tile(CB_S32, i, i);
            }
        }
        mm_k(o.wbf16 ? CB_W16 : CB_W8, rp, kt, pc, nq, s == 0);
        if (o.epi == E_RES_BIAS) {
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 0, 2 * r);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 1, 2 * r + 1);
            }
        } else if (o.epi == E_BIAS_GELU) {
            fast_gelu_init();
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                fast_gelu(i);
            }
        }
        tile_regs_commit();
        if (n16) {
            cb_pop_front(CB_S16, n16);
        }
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

// Streamed K-block matmul (W_SFC2 with E_RES_BIAS): preloads residual + bias on kb == 0!
DM_NOINL void mm_s(const TOp& o) {
    const uint32_t rp = o.rpb, pc = o.piece, nq = o.kt / pc, nt = 2 * rp;
    for (uint32_t kb = 0; kb < nq; ++kb) {
        cb_wait_front(CB_IN0, rp * pc);
        for (uint32_t s = 0; s < o.np; ++s) {
            if (kb == 0) {
                cb_wait_front(CB_S16, 2);
                cb_wait_front(CB_S32, nt);
            } else {
                cb_wait_front(CB_PART, nt);
            }
            tile_regs_acquire();
            if (kb == 0) {
                reconfig_data_format_srca(CB_S32);
                copy_init(CB_S32);
                for (uint32_t i = 0; i < nt; ++i) {
                    copy_tile(CB_S32, i, i);
                }
                mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_S16);
                for (uint32_t r = 0; r < rp; ++r) {
                    mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 0, 2 * r);
                    mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 1, 2 * r + 1);
                }
            } else {
                reconfig_data_format_srca(CB_PART);
                copy_init(CB_PART);
                for (uint32_t i = 0; i < nt; ++i) {
                    copy_tile(CB_PART, i, i);
                }
            }
            mm_k(o.wbf16 ? CB_W16 : CB_W8, rp, pc, pc, 1, false);
            tile_regs_commit();
            if (kb == 0) {
                cb_pop_front(CB_S16, 2);
                cb_pop_front(CB_S32, nt);
            } else {
                cb_pop_front(CB_PART, nt);
            }
            const uint32_t dst = (kb + 1 == nq) ? CB_O32 : CB_PART;
            cb_reserve_back(dst, nt);
            tile_regs_wait();
            pack_reconfig_data_format(dst);
            for (uint32_t i = 0; i < nt; ++i) {
                pack_tile<true>(i, dst, i);
            }
            tile_regs_release();
            cb_push_back(dst, nt);
        }
        cb_pop_front(CB_IN0, rp * pc);
    }
}

DM_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const bool is16 = (o.what == W_SQKV || o.what == W_SFC1 || o.what == W_PROJ);
    cb_point(CB_IN0, o.a[OA_IN0], (o.mode == MM_S ? IN0_SLOTS : o.kt / o.piece) * rp * o.piece, T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * 2 * o.piece, o.wbf16 ? T16 : T8);
    if (o.epi != E_NONE) {
        cb_point(CB_S16, o.a[OA_S16], 16, T16);
    }
    if (o.epi == E_RES_BIAS) {
        cb_point(CB_S32, o.a[OA_S32], 4 * rp, T32);
    }
    if (is16) {
        cb_point(CB_O16, o.a[OA_O16], 4 * rp, T16);
    } else {
        cb_point(CB_O32, o.a[OA_O32], 4 * rp, T32);
    }
    if (o.mode == MM_S) {
        cb_point(CB_PART, o.a[OA_PART], 3 * 2 * rp, T32);
        mm_s(o);
    } else {
        mm_r(o);
    }
}

DM_HOT void run_norm(const TOp& o) {
    const bool is_post = (o.what == W_POSTLN);
    cb_point(CB_X32, o.a[OA_X32], S_NORM_K, T32);
    cb_point(CB_O16, o.a[OA_O16], S_NORM_K, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2 * NCG_S, T32);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);
    if (is_post) {
        cb_point(CB_S16, o.a[OA_S16], 2 * S_NORM_K, T16);
    }

    cb_wait_front(CB_X32, S_NORM_K);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < S_NORM_K; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    mm_init_f<MathFidelity::HiFi4>(CB_X32, CB_CONST);
    for (uint32_t k = 0; k < S_NORM_K; ++k) {
        mm_f<MathFidelity::HiFi4>(CB_X32, CB_CONST, k, CST_ONES, 1);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 2);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    pack_to(1, CB_O32, 1);
    tile_regs_release();
    cb_push_back(CB_O32, 2);

    cb_wait_front(CB_R, 2 * NCG_S);
    if (is_post) {
        cb_wait_front(CB_S16, 2 * S_NORM_K);
    }
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_S; ++g) {
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, 2 * g, CST_ONES, 0);
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, 2 * g + 1, CST_ONES, 1);
    }
    fscale(0, INV_SD);
    fscale(1, INV_SD32);
    fmul(1, 1, 2);
    fsub(0, 2, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_S);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(CB_R, 2 * NCG_S);
    cb_reserve_back(CB_SCR, 2);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    pack_to(1, CB_SCR, 1);
    tile_regs_release();
    cb_push_back(CB_SCR, 2);
    cb_wait_front(CB_SCR, 2);

    for (uint32_t k0 = 0; k0 < S_NORM_K; k0 += 4) {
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
        if (is_post) {
            for (uint32_t j = 0; j < 4; ++j) {
                load(CB_S16, k0 + j, 5);
                fmul(j, 5, j);
                load(CB_S16, S_NORM_K + k0 + j, 7);
                fadd(j, 7, j);
            }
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
    cb_pop_front(CB_SCR, 2);
    cb_pop_front(CB_X32, S_NORM_K);
    if (is_post) {
        cb_pop_front(CB_S16, 2 * S_NORM_K);
    }
}

DM_HOT void run_rms(const TOp& o) {
    cb_point(CB_X32, o.a[OA_X32], S_NORM_K, T32);
    cb_point(CB_O16, o.a[OA_O16], S_NORM_K, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG_S, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);

    cb_wait_front(CB_X32, S_NORM_K);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < S_NORM_K; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);

    cb_wait_front(CB_R, NCG_S);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_S; ++g) {
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, g, CST_ONES, 0);
    }
    fscale(0, INV_SD);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_S);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(CB_R, NCG_S);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    for (uint32_t k0 = 0; k0 < S_NORM_K; k0 += 4) {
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
    cb_pop_front(CB_X32, S_NORM_K);
}

DM_HOT void flash_part(uint32_t q_off, uint32_t t0) {
    constexpr uint32_t N = 8;
    constexpr uint32_t KV_V = S_M * S_HD;
    cb_reserve_back(CB_SS, N);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t d = 0; d < S_HD; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_KV, q_off + d, (t0 + i) * S_HD + d, i);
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

    // Fuse O = P @ V (DST 0..2, S_HD=3) AND l = P @ ONES (DST 3) into ONE DST acquire!
    cb_reserve_back(CB_OP, S_HD);
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_KV, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE>(CB_SS, CB_KV, 0, S_HD, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, S_HD, 1, N)));
    for (uint32_t i = 0; i < N; ++i) {
        UNPACK((llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + (t0 + i) * S_HD, S_HD, 1, N)));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE>(0, S_HD, 1)));
    }
    mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
    for (uint32_t i = 0; i < N; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CST_ONES, S_HD);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OP);
    for (uint32_t d = 0; d < S_HD; ++d) {
        pack_tile<true>(d, CB_OP, d);
    }
    pack_to(S_HD, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_OP, S_HD);
    cb_push_back(CB_PL, 1);
    cb_pop_front(CB_SS, N);
}

DM_HOT void merge_4() {
    constexpr uint32_t NP = 4;
    cb_wait_front(CB_OP, NP * S_HD);
    cb_wait_front(CB_PM, NP);
    cb_wait_front(CB_PL, NP);
    cb_reserve_back(CB_D, NP);
    tile_regs_acquire();
    load(CB_PM, 0, 0);
    for (uint32_t i = 1; i < NP; ++i) {
        load(CB_PM, i, 1);
        fmax(0, 1, 0);
    }
    for (uint32_t i = 0; i < NP; ++i) {
        load(CB_PM, i, 1 + i);
        fsub(1 + i, 0, 1 + i);
        fexp(1 + i);
    }
    load(CB_PL, 0, 0);
    fmul(0, 1, 0);
    for (uint32_t i = 1; i < NP; ++i) {
        load(CB_PL, i, 7);
        fmul(7, 1 + i, 7);
        fadd(0, 7, 0);
    }
    frecip(0);
    for (uint32_t i = 0; i < NP; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    load(CB_CONST, CST_IDENT, 0);
    for (uint32_t i = 0; i < NP; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < NP; ++i) {
        pack_to(1 + i, CB_D, i);
    }
    tile_regs_release();
    cb_push_back(CB_D, NP);
    cb_wait_front(CB_D, NP);

    cb_reserve_back(CB_O16, S_HD);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_D, CB_OP);
    for (uint32_t i = 0; i < NP; ++i) {
        for (uint32_t d = 0; d < S_HD; ++d) {
            mm_f<MathFidelity::HiFi4>(CB_D, CB_OP, i, i * S_HD + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < S_HD; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, S_HD);
    cb_pop_front(CB_D, NP);
    cb_pop_front(CB_OP, NP * S_HD);
    cb_pop_front(CB_PM, NP);
    cb_pop_front(CB_PL, NP);
}

DM_OS void run_attn(const TOp& o) {
    cb_point(CB_Q, o.a[OA_Q], 8 * S_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * S_M * S_HD, T16);
    cb_point(CB_SS, o.a[OA_SS], 8, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_OP, o.a[OA_OP], 2 * 4 * S_HD, T16);
    cb_point(CB_PM, o.a[OA_PM], 2 * 4, T16);
    cb_point(CB_PL, o.a[OA_PL], 2 * 4, T32);
    cb_point(CB_D, o.a[OA_D], 4, T32);
    cb_point(CB_O16, o.a[OA_O16], 2 * S_HD, T16);
    cb_wait_front(CB_Q, 8 * S_HD);
    cb_wait_front(CB_KV, 2 * S_M * S_HD);
    for (uint32_t rr = 0; rr < 8; ++rr) {
        for (uint32_t c = 0; c < 4; ++c) {
            flash_part(rr * S_HD, c * 8);
        }
        merge_4();
    }
    cb_pop_front(CB_Q, 8 * S_HD);
    cb_pop_front(CB_KV, 2 * S_M * S_HD);
}

DM_OS void run_pool(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], 4, T16);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);
    for (uint32_t it = 0; it < o.nitems; ++it) {
        cb_wait_front(CB_IN0, 4);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0);
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, CST_PTOP, 0, 0);
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, CST_PTOP, 1, 0);
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, CST_PBOT, 2, 0);
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, CST_PBOT, 3, 0);
        tile_regs_commit();
        cb_pop_front(CB_IN0, 4);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
    }
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N_VIS);
    TOp o;
    for (uint32_t cam = 0; cam < NUM_CAMS; ++cam) {
        for (uint32_t op = 0; op < N_OPS_CAM; ++op) {
            read_opd(o);
            switch (o.kind) {
                case K_MM: run_mm(o); break;
                case K_NORM: run_norm(o); break;
                case K_RMS: run_rms(o); break;
                case K_ATTN: run_attn(o); break;
                case K_POOL: run_pool(o); break;
                default: break;
            }
        }
    }
    cb_pop_front(CB_CONST, CST_N_VIS);
}
