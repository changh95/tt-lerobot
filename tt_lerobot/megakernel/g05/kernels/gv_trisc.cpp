// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (G05_VISION) TRISC — optimized:
//   - ROW_MOP=true + k_steps block matmuls + LoFi on bfp8 blocks & Merger FC1/FC2
//   - Fast degree-4 Horner GELU (LREG12-14 hoisted), fast exp, fast recip, fast rsqrt
//   - Batched 4-tile LayerNorm pack + LoFi ELWADD bias-add in E_RES_BIAS
//   - Single ct=8 ROW_MOP Q@K^T on bfp8 [d, t] K layout + fused P@V + P@ONES + fast_recip!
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
#include "gv_defs.hpp"

using namespace g05;
using namespace gv;

namespace {

constexpr uint32_t EPS_V = get_compile_time_arg_val(CT_EPS_V);

#ifdef G05_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(G05_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity VIS_FID = (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi)
                                     ? MathFidelity::LoFi
                                     : MM_FID;
#ifdef G05_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(G05_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::g05_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, g05_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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
G05_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
G05_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
G05_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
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
    uint32_t kind, what, layer, rpb, kt, piece, np, p0, epi, wbf16, w_slots, in0_8, out_8;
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
    const bool out8 = (o.out_8 != 0);
    const bool out32 = (o.what == W_MFC2);
    const uint32_t ocb = out8 ? CB_O8 : (out32 ? CB_O32 : CB_O16);
    const bool res_bias = (o.what == W_VQKV || o.what == W_VO || o.what == W_VFC1 || o.what == W_VFC2);
    const uint32_t bias_base = (o.what == W_VQKV)   ? (o.layer * 10u)
                               : (o.what == W_VO)   ? (256u + o.layer * 4u)
                               : (o.what == W_VFC1) ? (352u + o.layer * 12u)
                                                    : (640u + o.layer * 4u);
    const uint32_t s16_n = 16;

    cb_point(icb, o.a[OA_IN0], nq * rp * pc, o.in0_8 ? T8 : T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * 2 * pc, o.wbf16 ? T16 : T8);
    if (!res_bias) {
        cb_point(CB_S16, o.a[OA_S16], s16_n, T16);
    }
    if (o.epi == E_RES_BIAS) {
        cb_point(CB_X16, o.a[OA_S32], 4 * rp, T16);
    }
    cb_point(ocb, o.a[out8 ? OA_O8 : (out32 ? OA_O32 : OA_O16)], 4 * rp, out8 ? T8 : (out32 ? T32 : T16));

    const uint32_t n32 = (o.epi == E_RES_BIAS) ? (2 * rp) : 0;
    const bool use_lofi = (!o.wbf16 && o.what != W_MFC2);
    for (uint32_t s = 0; s < o.np; ++s) {
        const uint32_t p = o.p0 + s;
        const bool do_rope = (o.epi == E_BIAS_ROPE && p < 32);
        const uint32_t n16 = res_bias ? 0u : ((o.epi == E_POS) ? (2 * rp) : 2u);
        if (n16) {
            cb_wait_front(CB_S16, n16);
        }
        if (n32) {
            cb_wait_front(CB_X16, n32);
        }
        tile_regs_acquire();
        if (res_bias) {
            const uint32_t br = bias_base + 2 * s;
            if (o.epi == E_RES_BIAS) {
                // Fuse residual (CB_X16) + boot-resident compact bias (CB_BIAS) in ONE hardware FPU bcast add!
                reconfig_data_format(CB_X16, CB_BIAS);
                add_bcast_rows_init(CB_X16, CB_BIAS);
                for (uint32_t r = 0; r < rp; ++r) {
                    add_tiles_bcast_rows(CB_X16, CB_BIAS, 2 * r + 0, (br + 0) >> 5, 2 * r + 0, (br + 0) & 31u);
                    add_tiles_bcast_rows(CB_X16, CB_BIAS, 2 * r + 1, (br + 1) >> 5, 2 * r + 1, (br + 1) & 31u);
                }
            } else {
                reconfig_data_format(CB_CONST, CB_BIAS);
                add_bcast_rows_init(CB_CONST, CB_BIAS);
                for (uint32_t r = 0; r < rp; ++r) {
                    add_tiles_bcast_rows(CB_CONST, CB_BIAS, CST_ZERO, (br + 0) >> 5, 2 * r + 0, (br + 0) & 31u);
                    add_tiles_bcast_rows(CB_CONST, CB_BIAS, CST_ZERO, (br + 1) >> 5, 2 * r + 1, (br + 1) & 31u);
                }
            }
        } else if (o.epi == E_POS) {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                copy_tile(CB_S16, i, i);
            }
        } else {
            reconfig_data_format_srca(CB_S16);
            copy_init(CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                copy_tile(CB_S16, 0, 2 * r);
                copy_tile(CB_S16, 1, 2 * r + 1);
            }
        }
        if (use_lofi) {
            mm_k<VIS_FID>(icb, wcb, rp, kt, pc, nq, s == 0);
        } else {
            mm_k<MM_FID>(icb, wcb, rp, kt, pc, nq, s == 0);
        }
        if (do_rope) {
            // Split-half 2D axial RoPE from boot-resident CB_ROPE (batched across rp=2 -> 2x fewer SFPU/UNPACK inits!)
            reconfig_data_format_srca(CB_ROPE);
            if (rp == 2) {
                copy_init(CB_ROPE);
                copy_tile(CB_ROPE, 1, 4);  // sin0_0
                copy_tile(CB_ROPE, 2, 5);  // cos1_0
                copy_tile(CB_ROPE, 5, 6);  // sin0_1
                copy_tile(CB_ROPE, 6, 7);  // cos1_1
                mul_binary_tile_init();
                mul_binary_tile(1, 4, 4);  // x1_0 * sin0_0
                mul_binary_tile(1, 5, 1);  // x1_0 * cos1_0
                mul_binary_tile(3, 6, 6);  // x1_1 * sin0_1
                mul_binary_tile(3, 7, 3);  // x1_1 * cos1_1
                copy_init(CB_ROPE);
                copy_tile(CB_ROPE, 3, 5);  // sin1_0
                copy_tile(CB_ROPE, 7, 7);  // sin1_1
                mul_binary_tile_init();
                mul_binary_tile(0, 5, 5);  // x0_0 * sin1_0
                mul_binary_tile(2, 7, 7);  // x0_1 * sin1_1
                add_binary_tile_init();
                add_binary_tile(1, 5, 1);  // out1_0
                add_binary_tile(3, 7, 3);  // out1_1
                copy_init(CB_ROPE);
                copy_tile(CB_ROPE, 0, 5);  // cos0_0
                copy_tile(CB_ROPE, 4, 7);  // cos0_1
                mul_binary_tile_init();
                mul_binary_tile(0, 5, 0);  // x0_0 * cos0_0
                mul_binary_tile(2, 7, 2);  // x0_1 * cos0_1
                add_binary_tile_init();
                add_binary_tile(0, 4, 0);  // out0_0
                add_binary_tile(2, 6, 2);  // out0_1
            } else {
                for (uint32_t r = 0; r < rp; ++r) {
                    const uint32_t a = 2 * r, b = 2 * r + 1;
                    const uint32_t base = 4 * r;
                    copy_init(CB_ROPE);
                    copy_tile(CB_ROPE, base + 1, 6);  // sin0 (-sin)
                    copy_tile(CB_ROPE, base + 2, 7);  // cos1
                    mul_binary_tile_init();
                    mul_binary_tile(b, 6, 6);  // x1 * sin0
                    mul_binary_tile(b, 7, b);  // x1 * cos1
                    copy_init(CB_ROPE);
                    copy_tile(CB_ROPE, base + 3, 7);  // sin1 (+sin)
                    mul_binary_tile_init();
                    mul_binary_tile(a, 7, 7);  // x0 * sin1
                    add_binary_tile_init();
                    add_binary_tile(b, 7, b);  // out1
                    copy_init(CB_ROPE);
                    copy_tile(CB_ROPE, base + 0, 7);  // cos0
                    mul_binary_tile_init();
                    mul_binary_tile(a, 7, a);  // x0 * cos0
                    add_binary_tile_init();
                    add_binary_tile(a, 6, a);  // out0
                }
            }
        } else if (o.epi == E_BIAS_GELU_TANH || o.epi == E_BIAS_GELU_EXACT) {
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
            cb_pop_front(CB_X16, n32);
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
    cb_pop_front(icb, rp * kt);
}

G05_HOT void run_norm(const TOp& o) {
    const bool out8 = (o.out_8 != 0);
    const uint32_t ocb = out8 ? CB_O8 : CB_O16;
    cb_point(CB_X16, o.a[OA_X32], 8, T16);
    cb_point(ocb, o.a[out8 ? OA_O8 : OA_O16], 8, out8 ? T8 : T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2 * NCG_V, T32);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);
    constexpr uint32_t INV_1024 = 0x3A800000u;
    constexpr uint32_t INV_1024_32 = 0x38000000u;

    cb_wait_front(CB_X16, 8);
    tile_regs_acquire();
    mul_acc_init(CB_X16, CB_X16);
    for (uint32_t k = 0; k < 8; ++k) {
        mul_acc(CB_X16, CB_X16, k, k, 0);
    }
    mm_init_f<MathFidelity::LoFi>(CB_X16, CB_CONST);
    for (uint32_t k = 0; k < 8; ++k) {
        mm_f<MathFidelity::LoFi>(CB_X16, CB_CONST, k, CST_ONES, 1);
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
    mm_init_f<MathFidelity::LoFi>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG_V; ++g) {
        mm_f<MathFidelity::LoFi>(CB_R, CB_CONST, 2 * g, CST_ONES, 0);
        mm_f<MathFidelity::LoFi>(CB_R, CB_CONST, 2 * g + 1, CST_ONES, 1);
    }
    fscale(0, INV_1024);
    fscale(1, INV_1024_32);
    fmul(1, 1, 2);
    fsub(0, 2, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_V);
    fast_rsqrt_init();
    fast_rsqrt(0);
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
        fpu_sub_init(CB_X16, CB_SCR);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_sub(CB_X16, CB_SCR, k0 + j, 1, j);
        }
        load(CB_SCR, 0, 6);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 6, j);
        }
        tile_regs_commit();
        cb_reserve_back(ocb, 4);
        tile_regs_wait();
        pack_reconfig_data_format(ocb);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile<true>(j, ocb, j);
        }
        tile_regs_release();
        cb_push_back(ocb, 4);
    }
    cb_pop_front(CB_SCR, 2);
    cb_pop_front(CB_X16, 8);
}

// Single-pass bfp8 FlashAttention over N = 8 key tiles ([d, t] K layout -> ONE ct=8 ROW_MOP Q@K^T!)
G05_HOT void run_attn(const TOp& o) {
    constexpr uint32_t N = V_CAM_MT;  // 8
    constexpr uint32_t KV_V = N * V_HD;
    const uint32_t nr = o.rpb;
    cb_point(CB_Q8, o.a[OA_Q], nr * V_HD, T8);
    cb_point(CB_KV8, o.a[OA_KV], 2 * N * V_HD, T8);
    cb_point(CB_SS, o.a[OA_SS], N, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_O8, o.a[OA_O8], 2 * V_HD, T8);

    cb_wait_front(CB_Q8, nr * V_HD);
    cb_wait_front(CB_KV8, 2 * N * V_HD);
    for (uint32_t rr = 0; rr < nr; ++rr) {
        const uint32_t q_off = rr * V_HD;
        cb_reserve_back(CB_SS, N);
        tile_regs_acquire();
        reconfig_data_format(CB_KV8, CB_Q8);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q8, CB_KV8, 1, N, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q8, CB_KV8, 1, N, 1, V_HD)));
        UNPACK(({
            for (uint32_t d = 0; d < V_HD; ++d) {
                llk_unpack_AB_matmul(CB_Q8, CB_KV8, q_off + d, d * N, N, 1, V_HD);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, N, 1, V_HD)));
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

        cb_reserve_back(CB_O8, V_HD);
        tile_regs_acquire();
        reconfig_data_format(CB_KV8, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV8, 0, 2, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV8, 0, 2, 1, N)));
        UNPACK(({
            for (uint32_t i = 0; i < N; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_KV8, i, KV_V + i * V_HD, 2, 1, N);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, 1, N)));
        reconfig_data_format(CB_CONST, CB_SS);
        MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, N)));
        UNPACK(({
            for (uint32_t i = 0; i < N; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CST_ONES, 1, 1, N);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(2, 1, 1, N)));
        fast_recip_init();
        fast_recip(2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        pack_tile<true>(0, CB_O8, 0);
        pack_tile<true>(1, CB_O8, 1);
        tile_regs_release();
        cb_push_back(CB_O8, V_HD);
        cb_pop_front(CB_SS, N);
    }
    cb_pop_front(CB_Q8, nr * V_HD);
    cb_pop_front(CB_KV8, 2 * N * V_HD);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_BASIC_N);
    cb_wait_front(CB_ROPE, 4 * NUM_CAMS);
    cb_wait_front(CB_BIAS, V_BIAS_TILES);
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
    cb_pop_front(CB_BIAS, V_BIAS_TILES);
    cb_pop_front(CB_ROPE, 4 * NUM_CAMS);
    cb_pop_front(CB_CONST, CST_BASIC_N);
}
