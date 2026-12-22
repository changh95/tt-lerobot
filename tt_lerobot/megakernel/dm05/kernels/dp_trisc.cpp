// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (DM05_PREFIX) TRISC:
//   - Interleaved text/image embedding scaling
//   - 34L Gemma3-4B: RMSNorm (PRE & POST_RES), QKV (bf16), fused QK-Norm+RoPE,
//     GQA 2:1 FlashAttention (HD=8, chunk=8, NP=3), O (bfp8), GeGLU (bfp8), Down (bfp8, MM_S)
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
#include "dp_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void dp_gelu_fast() {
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
inline void dp_gelu_fast_init() {}
}  // namespace ckernel::sfpu
#endif

using namespace dm05;
using namespace dp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_V = get_compile_time_arg_val(CT_EPS_V);
constexpr uint32_t INV_VD = get_compile_time_arg_val(CT_INV_VD);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);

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

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::dp_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dp_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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
    uint32_t kind, what, layer, mode, rpb, kt, piece, np, p0, epi, wbf16, w_slots, nitems;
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
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const bool is16 = (o.what == W_VQKV || o.what == W_VGU);
    const uint32_t ocb = is16 ? CB_O16 : CB_O32;
    const uint32_t nout = (o.epi == E_GEGLU) ? rp : (2 * rp);
    for (uint32_t s = 0; s < o.np; ++s) {
        tile_regs_acquire();
        mm_k(wcb, rp, kt, pc, nq, s == 0);
        if (o.epi == E_GEGLU) {
            fast_gelu_init();
            for (uint32_t r = 0; r < rp; ++r) {
                fast_gelu(2 * r + 1);
            }
            for (uint32_t r = 0; r < rp; ++r) {
                fmul(2 * r, 2 * r + 1, 2 * r);
            }
        }
        tile_regs_commit();
        cb_reserve_back(ocb, nout);
        tile_regs_wait();
        if (o.epi == E_GEGLU) {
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

// Streamed K-block matmul (W_VDOWN with E_NONE)
DM_NOINL void mm_s(const TOp& o) {
    const uint32_t rp = o.rpb, pc = o.piece, nq = o.kt / pc, nt = 2 * rp;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    for (uint32_t kb = 0; kb < nq; ++kb) {
        cb_wait_front(CB_IN0, rp * pc);
        for (uint32_t s = 0; s < o.np; ++s) {
            if (kb > 0) {
                cb_wait_front(CB_PART, nt);
            }
            tile_regs_acquire();
            if (kb > 0) {
                reconfig_data_format_srca(CB_PART);
                copy_init(CB_PART);
                for (uint32_t i = 0; i < nt; ++i) {
                    copy_tile(CB_PART, i, i);
                }
            }
            mm_k(wcb, rp, pc, pc, 1, false);
            tile_regs_commit();
            if (kb > 0) {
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
    const bool is16 = (o.what == W_VQKV || o.what == W_VGU);
    cb_point(CB_IN0, o.a[OA_IN0], (o.mode == MM_S ? IN0_SLOTS : o.kt / o.piece) * rp * o.piece, T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * 2 * o.piece, o.wbf16 ? T16 : T8);
    if (is16) {
        cb_point(CB_O16, o.a[OA_O16], 4 * rp, T16);
    } else {
        cb_point(CB_O32, o.a[OA_O32], 4 * rp, T32);
    }
    if (o.mode == MM_S) {
        cb_point(CB_PART, o.a[OA_PART], 5 * 2 * rp, T32);
        mm_s(o);
    } else {
        mm_r(o);
    }
}

DM_HOT void run_norm(const TOp& o) {
    const bool is_post = (o.what == W_VPOST_ATTN || o.what == W_VPOST_MLP);
    cb_point(CB_X32, o.a[OA_X32], V_NORM_K, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG_V, T32);
    cb_point(CB_STAT, o.a[OA_D], 1, T32);
    if (is_post) {
        cb_point(CB_S16, o.a[OA_S16], V_NORM_K, T16);
        cb_point(CB_S32, o.a[OA_S32], V_NORM_K, T32);
        cb_point(CB_O32, o.a[OA_O32], 8, T32);
    } else {
        cb_point(CB_O16, o.a[OA_O16], V_NORM_K, T16);
    }

    cb_wait_front(CB_X32, V_NORM_K);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < V_NORM_K; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_STAT, 1);
    tile_regs_wait();
    pack_to(0, CB_STAT, 0);
    tile_regs_release();
    cb_push_back(CB_STAT, 1);

    cb_wait_front(CB_R, NCG_V);
    if (is_post) {
        cb_wait_front(CB_S16, V_NORM_K);
        cb_wait_front(CB_S32, V_NORM_K);
    }
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_V; ++g) {
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, g, CST_ONES, 0);
    }
    fscale(0, INV_VD);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_V);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(CB_R, NCG_V);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    if (is_post) {
        for (uint32_t k0 = 0; k0 < V_NORM_K; k0 += 4) {
            tile_regs_acquire();
            fpu_mul_init(CB_X32, CB_SCR);
            for (uint32_t j = 0; j < 4; ++j) {
                fpu_mul(CB_X32, CB_SCR, k0 + j, 0, j);
            }
            for (uint32_t j = 0; j < 4; ++j) {
                load(CB_S16, k0 + j, 6);
                fmul(j, 6, j);
                load(CB_S32, k0 + j, 7);
                fadd(j, 7, j);
            }
            tile_regs_commit();
            cb_reserve_back(CB_O32, 4);
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_to(j, CB_O32, j);
            }
            tile_regs_release();
            cb_push_back(CB_O32, 4);
        }
        cb_pop_front(CB_S16, V_NORM_K);
        cb_pop_front(CB_S32, V_NORM_K);
    } else {
        for (uint32_t k0 = 0; k0 < V_NORM_K; k0 += 4) {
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
    }
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_X32, V_NORM_K);
}

// Fused QK-Norm + (1+w) * (1/16 if Q) + Split-Half RoPE (0 cross-core sync!)
DM_HOT void run_qk_rope(const TOp& o) {
    cb_point(CB_Q, o.a[OA_Q], V_HD, T16);
    cb_point(CB_S16, o.a[OA_S16], 3 * V_HD, T16);
    cb_point(CB_D, o.a[OA_D], 2, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_O16, o.a[OA_O16], 4, T16);

    for (uint32_t it = 0; it < o.nitems; ++it) {
        cb_wait_front(CB_Q, V_HD);
        cb_wait_front(CB_S16, 3 * V_HD);

        // 1. Sum of squares over 8 HD tiles -> CB_D[0] (PACK-only CB!)
        tile_regs_acquire();
        mul_acc_init(CB_Q, CB_Q);
        for (uint32_t d = 0; d < V_HD; ++d) {
            mul_acc(CB_Q, CB_Q, d, d, 0);
        }
        tile_regs_commit();
        cb_reserve_back(CB_D, 1);
        tile_regs_wait();
        pack_to(0, CB_D, 0);
        tile_regs_release();
        cb_push_back(CB_D, 1);
        cb_wait_front(CB_D, 1);

        // 2. Rowsum * (1/256) + eps -> rsqrt -> CB_SCR[0]
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_D, CB_CONST);
        mm_f<MathFidelity::HiFi4>(CB_D, CB_CONST, 0, CST_ONES, 0);
        fscale(0, INV_HD);
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_V);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        cb_pop_front(CB_D, 1);
        cb_reserve_back(CB_SCR, 1);
        tile_regs_wait();
        pack_to(0, CB_SCR, 0);
        tile_regs_release();
        cb_push_back(CB_SCR, 1);
        cb_wait_front(CB_SCR, 1);

        // 3. Apply rstd * w + split-half RoPE for pairs (d, d+4), d = 0..3
        for (uint32_t d = 0; d < 4; ++d) {
            tile_regs_acquire();
            fpu_mul_init(CB_Q, CB_SCR);
            fpu_mul(CB_Q, CB_SCR, d, 0, 0);
            fpu_mul(CB_Q, CB_SCR, d + 4, 0, 1);
            load(CB_S16, d, 6);
            fmul(0, 6, 0);
            load(CB_S16, d + 4, 6);
            fmul(1, 6, 1);

            // Split-half RoPE: out0 = xa*cos0 + xb*sin0, out1 = xb*cos1 + xa*sin1
            load(CB_S16, 16 + d, 6);      // sin0 (-sin)
            fmul(1, 6, 6);                // xb * sin0
            load(CB_S16, 8 + d + 4, 7);   // cos1
            fmul(1, 7, 1);                // xb * cos1
            load(CB_S16, 16 + d + 4, 7);  // sin1 (+sin)
            fmul(0, 7, 7);                // xa * sin1
            fadd(1, 7, 1);                // out1
            load(CB_S16, 8 + d, 7);       // cos0
            fmul(0, 7, 0);                // xa * cos0
            fadd(0, 6, 0);                // out0
            tile_regs_commit();

            cb_reserve_back(CB_O16, 2);
            tile_regs_wait();
            pack_to(0, CB_O16, 0);
            pack_to(1, CB_O16, 1);
            tile_regs_release();
            cb_push_back(CB_O16, 2);
        }

        cb_pop_front(CB_SCR, 1);
        cb_pop_front(CB_Q, V_HD);
        cb_pop_front(CB_S16, 3 * V_HD);
    }
}

DM_HOT void flash_part(uint32_t q_off, uint32_t t0, uint32_t n, uint32_t ss_addr) {
    constexpr uint32_t KV_V = PT * V_HD;
    cb_point(CB_SS, ss_addr, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_KV, q_off + d, (t0 + i) * V_HD + d, i);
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

    // P @ V into DST 0..7 (V_HD = 8)
    cb_reserve_back(CB_OP, V_HD);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SS, CB_KV);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            mm_f<ATT_FID>(CB_SS, CB_KV, i, KV_V + (t0 + i) * V_HD + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < V_HD; ++d) {
        pack_to(d, CB_OP, d);
    }
    tile_regs_release();
    cb_push_back(CB_OP, V_HD);
    cb_pop_front(CB_SS, n);
}

DM_HOT void merge_parts(uint32_t np) {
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

    cb_reserve_back(CB_O16, V_HD);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_D, CB_OP);
    for (uint32_t i = 0; i < np; ++i) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            mm_f<MathFidelity::HiFi4>(CB_D, CB_OP, i, i * V_HD + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < V_HD; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, V_HD);
    cb_pop_front(CB_D, np);
    cb_pop_front(CB_OP, np * V_HD);
    cb_pop_front(CB_PM, np);
    cb_pop_front(CB_PL, np);
}

DM_OS void run_attn(const TOp& o) {
    constexpr uint32_t NP = ceil_div(PT, 8);
    cb_point(CB_Q, o.a[OA_Q], V_GQA * V_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * PT * V_HD, T16);
    cb_point(CB_MSK, o.a[OA_MSK], PT, T16);
    cb_point(CB_SS, o.a[OA_SS], 8, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 2 * NP, T32);
    cb_point(CB_OP, o.a[OA_OP], 2 * NP * V_HD, T16);
    cb_point(CB_PM, o.a[OA_PM], 2 * NP, T16);
    cb_point(CB_D, o.a[OA_D], NP, T32);
    cb_point(CB_O16, o.a[OA_O16], 2 * V_HD, T16);

    cb_wait_front(CB_Q, V_GQA * V_HD);
    cb_wait_front(CB_KV, 2 * PT * V_HD);
    cb_wait_front(CB_MSK, PT);
    for (uint32_t hh = 0; hh < V_GQA; ++hh) {
        for (uint32_t t0 = 0; t0 < PT; t0 += 8) {
            const uint32_t n = (PT - t0 < 8) ? (PT - t0) : 8;
            flash_part(hh * V_HD, t0, n, o.a[OA_SS]);
        }
        merge_parts(NP);
    }
    cb_pop_front(CB_Q, V_GQA * V_HD);
    cb_pop_front(CB_KV, 2 * PT * V_HD);
    cb_pop_front(CB_MSK, PT);
}

DM_OS void run_embed(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], 21, T16);
    cb_point(CB_O32, o.a[OA_O32], 8, T32);
    cb_wait_front(CB_S16, 21);
    for (uint32_t t0 = 0; t0 < 20; t0 += 4) {
        tile_regs_acquire();
        fpu_mul_init(CB_S16, CB_S16);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_mul(CB_S16, CB_S16, t0 + j, 20, j);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O32, 4);
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            pack_to(j, CB_O32, j);
        }
        tile_regs_release();
        cb_push_back(CB_O32, 4);
    }
    cb_pop_front(CB_S16, 21);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N_BASE);
    TOp o;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        read_opd(o);
        switch (o.kind) {
            case K_MM: run_mm(o); break;
            case K_NORM: run_norm(o); break;
            case K_QK_ROPE: run_qk_rope(o); break;
            case K_ATTN: run_attn(o); break;
            case K_EMBED: run_embed(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_CONST, CST_N_BASE);
}
