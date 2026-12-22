// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3N_PREFIX) TRISC:
//   - Token embedding bf16 -> fp32
//   - 36L Qwen3-VL Understanding: RMSNorm(1e-6), bfp8 QKV(ct=2) / O(ct=4,+res) / GU(ct=4,SwiGLU) / DOWN(ct=2,+res),
//     fused QK-RMSNorm + Split-Half 3D M-RoPE, single-chunk GQA 4:1 causal FlashAttn (fused O + l + recip(l) in DST!)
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
#include "cp_defs.hpp"

using namespace c3n;
using namespace cp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t RMS_EPS_BITS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D = get_compile_time_arg_val(CT_INV_D);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);

#ifdef C3N_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(C3N_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef C3N_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(C3N_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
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

C3_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
C3_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
C3_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
C3_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
C3_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
C3_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

template <uint32_t CT>
C3_NOINL void mm_k(uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, CB_W8, 0, CT, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, CT, 1, kt)));
    const uint32_t pt = CT * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(CB_IN0, pc * (q + 1));
        }
        cb_wait_front(CB_W8, pt);
        for (uint32_t k = 0; k < pc; ++k) {
            UNPACK((llk_unpack_AB_matmul(CB_IN0, CB_W8, q * pc + k, CT * k, CT, 1, kt)));
            MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, CT, 1)));
        }
        cb_pop_front(CB_W8, pt);
    }
}

struct TOp {
    uint32_t kind, what, layer, kt, piece, np, p0, epi, res, ct, w_slots, nitems;
    uint32_t a[OA_N];
};

C3_OS void read_opd(TOp& o) {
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

C3_OS void run_mm(const TOp& o) {
    const uint32_t kt = o.kt, pc = o.piece, nq = kt / pc, ct = o.ct;
    const bool is32 = (o.res != 0);
    const bool is_glu = (o.epi == E_SWIGLU);
    const uint32_t nout = is_glu ? (ct / 2) : ct;
    const uint32_t ocb = is32 ? CB_O32 : CB_O16;
    cb_point(CB_IN0, o.a[OA_IN0], nq * pc, T16);
    cb_point(CB_W8, o.a[OA_W], o.w_slots * ct * pc, T8);
    if (is32) {
        cb_point(CB_S32, o.a[OA_S32], 2 * ct, T32);
        cb_point(CB_O32, o.a[OA_O32], 2 * ct, T32);
    } else {
        cb_point(CB_O16, o.a[OA_O16], 2 * nout, T16);
    }

    for (uint32_t s = 0; s < o.np; ++s) {
        if (is32) {
            cb_wait_front(CB_S32, ct);
        }
        tile_regs_acquire();
        if (is32) {
            for (uint32_t t = 0; t < ct; ++t) {
                load(CB_S32, t, t);
            }
        }
        if (ct == 4) {
            mm_k<4>(kt, pc, nq, s == 0);
        } else {
            mm_k<2>(kt, pc, nq, s == 0);
        }
        if (is_glu) {
            silu_tile_init();
            for (uint32_t j = 0; j < nout; ++j) {
                silu_tile(2 * j + 1);
            }
            for (uint32_t j = 0; j < nout; ++j) {
                fmul(2 * j, 2 * j + 1, 2 * j);
            }
        }
        tile_regs_commit();
        if (is32) {
            cb_pop_front(CB_S32, ct);
        }
        cb_reserve_back(ocb, nout);
        tile_regs_wait();
        if (is_glu) {
            for (uint32_t j = 0; j < nout; ++j) {
                pack_to(2 * j, ocb, j);
            }
        } else {
            for (uint32_t t = 0; t < nout; ++t) {
                pack_to(t, ocb, t);
            }
        }
        tile_regs_release();
        cb_push_back(ocb, nout);
    }
    cb_pop_front(CB_IN0, kt);
}

C3_HOT void run_norm(const TOp& o) {
    cb_point(CB_X32, o.a[OA_X32], NORM_K, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG, T32);
    cb_point(CB_STAT, o.a[OA_D], 1, T32);
    cb_point(CB_O16, o.a[OA_O16], NORM_K, T16);

    cb_wait_front(CB_X32, NORM_K);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < NORM_K; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_STAT, 1);
    tile_regs_wait();
    pack_to(0, CB_STAT, 0);
    tile_regs_release();
    cb_push_back(CB_STAT, 1);

    cb_wait_front(CB_R, NCG);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG; ++g) {
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, g, CST_ONES, 0);
    }
    fscale(0, INV_D);
    binop_with_scalar_tile_init();
    add_unary_tile(0, RMS_EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(CB_R, NCG);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    for (uint32_t k0 = 0; k0 < NORM_K; k0 += 4) {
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
    cb_pop_front(CB_X32, NORM_K);
}

// Qwen3-VL Understanding Pathway: BOTH Q and K get QK-RMSNorm(128, eps=1e-6) * w + Split-Half 3D M-RoPE!
C3_HOT void run_qk_rope(const TOp& o) {
    cb_point(CB_Q, o.a[OA_Q], HD_T, T16);
    cb_point(CB_S16, o.a[OA_S16], 3 * HD_T, T16);
    cb_point(CB_D, o.a[OA_D], 2, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_O16, o.a[OA_O16], 4, T16);

    for (uint32_t w = 0; w < o.nitems; ++w) {
        cb_wait_front(CB_Q, HD_T);
        cb_wait_front(CB_S16, 3 * HD_T);

        // 1. Sum of squares over HD_T = 4 tiles -> CB_D[0]
        tile_regs_acquire();
        mul_acc_init(CB_Q, CB_Q);
        for (uint32_t d = 0; d < HD_T; ++d) {
            mul_acc(CB_Q, CB_Q, d, d, 0);
        }
        tile_regs_commit();
        cb_reserve_back(CB_D, 1);
        tile_regs_wait();
        pack_to(0, CB_D, 0);
        tile_regs_release();
        cb_push_back(CB_D, 1);
        cb_wait_front(CB_D, 1);

        // 2. rstd -> CB_SCR[0]
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_D, CB_CONST);
        mm_f<MathFidelity::HiFi4>(CB_D, CB_CONST, 0, CST_ONES, 0);
        fscale(0, INV_HD);
        binop_with_scalar_tile_init();
        add_unary_tile(0, RMS_EPS_BITS);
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

        // 3. Apply rstd * w + Split-Half M-RoPE for pairs (d, d+2), d = 0..1
        for (uint32_t d = 0; d < 2; ++d) {
            tile_regs_acquire();
            fpu_mul_init(CB_Q, CB_SCR);
            fpu_mul(CB_Q, CB_SCR, d, 0, 0);
            fpu_mul(CB_Q, CB_SCR, d + 2, 0, 1);
            load(CB_S16, d, 6);
            fmul(0, 6, 0);
            load(CB_S16, d + 2, 6);
            fmul(1, 6, 1);

            load(CB_S16, 8 + d, 6);       // sin0 (-sin)
            fmul(1, 6, 6);                // xb * sin0
            load(CB_S16, 4 + d + 2, 7);   // cos1
            fmul(1, 7, 1);                // xb * cos1
            load(CB_S16, 8 + d + 2, 7);   // sin1 (+sin)
            fmul(0, 7, 7);                // xa * sin1
            fadd(1, 7, 1);                // out1
            load(CB_S16, 4 + d, 7);       // cos0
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
        cb_pop_front(CB_Q, HD_T);
        cb_pop_front(CB_S16, 3 * HD_T);
    }
}

// Exact single-chunk causal GQA 4:1 attention for PT <= 8 (fused O = P@V, l = P@1, recip(l) in ONE DST acquire!)
C3_HOT void run_attn(const TOp& o) {
    constexpr uint32_t KV_V = PT * HD_T;
    cb_point(CB_Q, o.a[OA_Q], GQA * HD_T, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * PT * HD_T, T16);
    cb_point(CB_MSK, o.a[OA_MSK], PT, T16);
    cb_point(CB_SS, o.a[OA_SS], PT, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_O16, o.a[OA_O16], 2 * HD_T, T16);

    cb_wait_front(CB_Q, GQA * HD_T);
    cb_wait_front(CB_KV, 2 * PT * HD_T);
    cb_wait_front(CB_MSK, PT);

    for (uint32_t hh = 0; hh < GQA; ++hh) {
        const uint32_t q_off = hh * HD_T;

        // 1. S[0..PT-1] = Q @ K^T + mask_2d
        cb_reserve_back(CB_SS, PT);
        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
        for (uint32_t i = 0; i < PT; ++i) {
            for (uint32_t d = 0; d < HD_T; ++d) {
                mm_f<ATT_FID>(CB_Q, CB_KV, q_off + d, i * HD_T + d, i);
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

        // 2. m = row_max(S)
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

        // 3. P = exp(S - m)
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

        // 4. Fused O = (P @ V) * recip(P @ ONES) right inside fp32 DST (zero L1 roundtrip!)
        cb_reserve_back(CB_O16, HD_T);
        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_SS, CB_KV);
        for (uint32_t i = 0; i < PT; ++i) {
            for (uint32_t d = 0; d < HD_T; ++d) {
                mm_f<ATT_FID>(CB_SS, CB_KV, i, KV_V + i * HD_T + d, d);
            }
        }
        mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
        for (uint32_t i = 0; i < PT; ++i) {
            mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CST_ONES, HD_T);
        }
        frecip(HD_T);
        for (uint32_t d = 0; d < HD_T; ++d) {
            fmul(d, HD_T, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < HD_T; ++d) {
            pack_to(d, CB_O16, d);
        }
        tile_regs_release();
        cb_push_back(CB_O16, HD_T);
        cb_pop_front(CB_SS, PT);
    }

    cb_pop_front(CB_Q, GQA * HD_T);
    cb_pop_front(CB_KV, 2 * PT * HD_T);
    cb_pop_front(CB_MSK, PT);
}

C3_OS void run_embed(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], NORM_K, T16);
    cb_point(CB_O32, o.a[OA_O32], 8, T32);
    cb_wait_front(CB_S16, NORM_K);
    for (uint32_t t0 = 0; t0 < NORM_K; t0 += 4) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            load(CB_S16, t0 + j, j);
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
    cb_pop_front(CB_S16, NORM_K);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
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
    cb_pop_front(CB_CONST, CST_N);
}
