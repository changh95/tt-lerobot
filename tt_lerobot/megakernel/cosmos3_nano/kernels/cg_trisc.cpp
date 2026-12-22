// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3N_GEN_DENOISE) TRISC:
//   - W_GEN_IN: fp32 X_VID/X_ACT @ bf16 vae2llm/act2llm + bias + masked timestep embed -> X_G
//   - 36L Qwen3-VL Generation: RMSNorm(1e-6), bfp8 QKV(ct=2) / O(ct=4,+res) / GU(ct=4,SwiGLU) / DOWN(ct=2,+res),
//     QK-Norm + Split-Half 3D M-RoPE, Joint Bidirectional GQA 4:1 FlashAttn over [PT | 9] (fused O+l!)
//   - W_RMS_FIN + W_GEN_OUT: llm2vae/llm2action + masked velocity + exact fp32 UniPC/Euler ODE step update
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
#include "cg_defs.hpp"

using namespace c3n;
using namespace cg;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t NKT = PT + GT;
constexpr uint32_t NP_ATTN = ceil_div(NKT, 8);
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
C3_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
C3_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
C3_NOINL void fexp(uint32_t a) {
    exp_tile_init<false>();
    exp_tile<false>(a);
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
    uint32_t kind, what, layer, step, kt, piece, np, p0, epi, res, ct, w_slots, nitems;
    uint32_t a[OA_N];
    uint32_t sch[9];
};

C3_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    o.kind = read_tile_value(CB_OPD, 0, OD_KIND);
    if (o.kind != K_NOP && o.kind != K_DONE) {
        uint32_t* f = &o.kind;
        for (uint32_t i = 1; i < OD_A; ++i) {
            f[i] = read_tile_value(CB_OPD, 0, i);
        }
        for (uint32_t i = 0; i < OA_N; ++i) {
            o.a[i] = read_tile_value(CB_OPD, 0, OD_A + i);
        }
        if (o.kind == K_GEN_OUT) {
            for (uint32_t j = 0; j < 9; ++j) {
                o.sch[j] = read_tile_value(CB_OPD, 0, OD_SCH0 + j);
            }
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

C3_HOT void flash_part(uint32_t q_off, uint32_t t0, uint32_t n, uint32_t ss_addr) {
    constexpr uint32_t KV_V = NKT * HD_T;
    cb_point(CB_SS, ss_addr, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_KV, q_off + d, (t0 + i) * HD_T + d, i);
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

    // Fuse O = P @ V (DST 0..3) and l = P @ ONES (DST 4) into ONE DST acquire!
    cb_reserve_back(CB_OP, HD_T);
    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SS, CB_KV);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f<ATT_FID>(CB_SS, CB_KV, i, KV_V + (t0 + i) * HD_T + d, d);
        }
    }
    mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CST_ONES, HD_T);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < HD_T; ++d) {
        pack_to(d, CB_OP, d);
    }
    pack_to(HD_T, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_OP, HD_T);
    cb_push_back(CB_PL, 1);
    cb_pop_front(CB_SS, n);
}

C3_HOT void merge_parts(uint32_t np) {
    cb_wait_front(CB_OP, np * HD_T);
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

    cb_reserve_back(CB_O16, HD_T);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_D, CB_OP);
    for (uint32_t i = 0; i < np; ++i) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f<MathFidelity::HiFi4>(CB_D, CB_OP, i, i * HD_T + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < HD_T; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, HD_T);
    cb_pop_front(CB_D, np);
    cb_pop_front(CB_OP, np * HD_T);
    cb_pop_front(CB_PM, np);
    cb_pop_front(CB_PL, np);
}

C3_OS void run_attn(const TOp& o) {
    cb_point(CB_Q, o.a[OA_Q], GQA * HD_T, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * NKT * HD_T, T16);
    cb_point(CB_MSK, o.a[OA_MSK], NKT, T16);
    cb_point(CB_SS, o.a[OA_SS], 8, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 2 * NP_ATTN, T32);
    cb_point(CB_OP, o.a[OA_OP], 2 * NP_ATTN * HD_T, T16);
    cb_point(CB_PM, o.a[OA_PM], 2 * NP_ATTN, T16);
    cb_point(CB_D, o.a[OA_D], NP_ATTN, T32);
    cb_point(CB_O16, o.a[OA_O16], 2 * HD_T, T16);

    cb_wait_front(CB_Q, GQA * HD_T);
    cb_wait_front(CB_KV, 2 * NKT * HD_T);
    cb_wait_front(CB_MSK, NKT);
    for (uint32_t hh = 0; hh < GQA; ++hh) {
        for (uint32_t t0 = 0; t0 < NKT; t0 += 8) {
            const uint32_t n = (NKT - t0 < 8) ? (NKT - t0) : 8;
            flash_part(hh * HD_T, t0, n, o.a[OA_SS]);
        }
        merge_parts(NP_ATTN);
    }
    cb_pop_front(CB_Q, GQA * HD_T);
    cb_pop_front(CB_KV, 2 * NKT * HD_T);
    cb_pop_front(CB_MSK, NKT);
}

C3_OS void run_gen_in(const TOp& o, uint32_t lin) {
    const uint32_t r = lin / NCG;
    const bool is_act = (r == VID_T);
    const uint32_t kin = is_act ? ACT_DIM_T : PATCH_T;
    const uint32_t n16 = 2 * NORM_K + (is_act ? 0u : 1u);

    cb_point(CB_X32, o.a[OA_X32], kin, T32);
    cb_point(CB_W16, o.a[OA_W], NORM_K * kin, T16);
    cb_point(CB_S16, o.a[OA_S16], n16, T16);
    cb_point(CB_O32, o.a[OA_O32], 8, T32);

    cb_wait_front(CB_X32, kin);
    cb_wait_front(CB_W16, NORM_K * kin);
    cb_wait_front(CB_S16, n16);

    for (uint32_t j0 = 0; j0 < NORM_K; j0 += 4) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            load(CB_S16, j0 + j, j);             // bias
            load(CB_S16, NORM_K + j0 + j, 6);    // t_emb
            if (!is_act) {
                load(CB_S16, 2 * NORM_K, 7);     // v_noisy_mask[r]
                fmul(6, 7, 6);
            }
            fadd(j, 6, j);
        }
        mm_init_f<MathFidelity::HiFi4>(CB_X32, CB_W16);
        for (uint32_t k = 0; k < kin; ++k) {
            for (uint32_t j = 0; j < 4; ++j) {
                mm_f<MathFidelity::HiFi4>(CB_X32, CB_W16, k, (j0 + j) * kin + k, j);
            }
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

    cb_pop_front(CB_X32, kin);
    cb_pop_front(CB_W16, NORM_K * kin);
    cb_pop_front(CB_S16, n16);
}

C3_OS void run_gen_out(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], D_T, T16);
    cb_point(CB_W16, o.a[OA_W], D_T, T16);
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_S32, o.a[OA_S32], 4, T32);
    cb_point(CB_O32, o.a[OA_O32], 4, T32);

    cb_wait_front(CB_IN0, D_T);
    cb_wait_front(CB_W16, D_T);
    cb_wait_front(CB_S16, 2);
    cb_wait_front(CB_S32, 4);

    tile_regs_acquire();
    // 1. v_masked = (XN_G @ W + b) * mask -> DST[0]
    load(CB_S16, 0, 0);
    mm_init_f<MathFidelity::HiFi4>(CB_IN0, CB_W16);
    for (uint32_t k = 0; k < D_T; ++k) {
        mm_f<MathFidelity::HiFi4>(CB_IN0, CB_W16, k, k, 0);
    }
    load(CB_S16, 1, 1);
    fmul(0, 1, 0);

    // 2. mt = x_t - sigma_s * v_masked -> DST[1]
    fscale(0, o.sch[0]);
    load(CB_S32, 0, 1);
    fsub(1, 0, 1);

    // 3. x_cur -> DST[2] (UniPC corrector if use_corr != 0, else x_t)
    if (o.sch[1] != 0) {
        load(CB_S32, 1, 2);
        fscale(2, o.sch[2]);  // c_xl * x_last
        load(CB_S32, 2, 4);
        fscale(4, o.sch[3]);  // c_m0 * m0
        fadd(2, 4, 2);
        if (o.sch[4] != 0) {
            load(CB_S32, 3, 4);
            fscale(4, o.sch[4]);  // c_m1 * m1
            fadd(2, 4, 2);
        }
        load(CB_CONST, CST_ONES, 4);
        fscale(4, o.sch[5]);      // c_mt * mt
        fmul(4, 1, 4);
        fadd(2, 4, 2);
    } else {
        load(CB_S32, 0, 2);
    }

    // 4. x_next -> DST[3], old_m0 -> DST[5]
    if (o.sch[6] != 0) {
        load(CB_CONST, CST_ONES, 3);
        fscale(3, o.sch[6]);
        fmul(3, 2, 3);  // p_x * x_cur
    } else {
        load(CB_CONST, CST_ZERO, 3);
    }
    load(CB_CONST, CST_ONES, 4);
    fscale(4, o.sch[7]);
    fmul(4, 1, 4);  // p_m0 * mt
    fadd(3, 4, 3);

    load(CB_S32, 2, 5);  // old_m0 -> becomes new m1
    if (o.sch[8] != 0) {
        load(CB_CONST, CST_ONES, 4);
        fscale(4, o.sch[8]);
        fmul(4, 5, 4);  // p_m1 * old_m0
        fadd(3, 4, 3);
    }
    tile_regs_commit();

    cb_reserve_back(CB_O32, 4);
    tile_regs_wait();
    pack_to(3, CB_O32, 0);  // x_next
    pack_to(2, CB_O32, 1);  // x_cur -> x_last
    pack_to(1, CB_O32, 2);  // mt -> m0
    pack_to(5, CB_O32, 3);  // old_m0 -> m1
    tile_regs_release();
    cb_push_back(CB_O32, 4);

    cb_pop_front(CB_IN0, D_T);
    cb_pop_front(CB_W16, D_T);
    cb_pop_front(CB_S16, 2);
    cb_pop_front(CB_S32, 4);
}

}  // namespace

void kernel_main() {
    const uint32_t lin = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
    TOp o;
    while (true) {
        read_opd(o);
        if (o.kind == K_DONE) {
            break;
        }
        switch (o.kind) {
            case K_MM: run_mm(o); break;
            case K_NORM: run_norm(o); break;
            case K_QK_ROPE: run_qk_rope(o); break;
            case K_ATTN: run_attn(o); break;
            case K_GEN_IN: run_gen_in(o, lin); break;
            case K_GEN_OUT: run_gen_out(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_CONST, CST_N);
}
