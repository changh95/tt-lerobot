// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (SMOL_PREFIX) TRISC:
//   - Language embed scaling (sqrt(960)) + State proj
//   - 16L SmolVLM2 Llama: RMSNorm, QKV + split-half RoPE, GQA 3:1 Attention (single-pass for PT<=8,
//     chunked flash-merge for PT>8), O+res, SwiGLU (silu(gate)*up), Down+res, & Odd-layer Cross-KV proj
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
#include "sp_defs.hpp"

using namespace smol;
using namespace sp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_V = get_compile_time_arg_val(CT_EPS_V);
constexpr uint32_t INV_VD = get_compile_time_arg_val(CT_INV_VD);
constexpr uint32_t EMB_SC = get_compile_time_arg_val(CT_EMB_SC);

#ifdef SMOL_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(SMOL_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi3;
#endif
#ifdef SMOL_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(SMOL_ATT_FID);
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

SMOL_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
SMOL_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
SMOL_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
SMOL_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
SMOL_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
SMOL_NOINL void fexp(uint32_t a) {
    exp_tile_init<false>();
    exp_tile<false>(a);
}
SMOL_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
SMOL_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
SMOL_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

SMOL_NOINL void mm_k(uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(CB_W, CB_IN0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, CB_W, 0, 2, rp)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W, 0, 2, rp, kt)));
    const uint32_t pt = 2 * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(CB_IN0, rp * pc * (q + 1));
        }
        cb_wait_front(CB_W, pt);
        for (uint32_t k = 0; k < pc; ++k) {
            UNPACK((llk_unpack_AB_matmul(CB_IN0, CB_W, q * pc + k, 2 * k, 2, rp, kt)));
            MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, 2, rp)));
        }
        cb_pop_front(CB_W, pt);
    }
}

struct TOp {
    uint32_t kind, what, layer, rpb, kt, piece, np, p0, epi, w_slots;
    uint32_t a[OA_N];
};

SMOL_OS void read_opd(TOp& o) {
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

SMOL_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc;
    const bool is16 = (o.what == W_VQKV || o.what == W_VGU || o.what == W_CROSS_K || o.what == W_CROSS_V);
    const uint32_t ocb = is16 ? CB_O16 : CB_O32;
    cb_point(CB_IN0, o.a[OA_IN0], nq * rp * pc, T16);
    cb_point(CB_W, o.a[OA_W], o.w_slots * 2 * pc, T16);
    if (o.epi == E_ROPE) {
        cb_point(CB_S16, o.a[OA_S16], 8 * rp, T16);
    }
    if (o.epi == E_RES || o.epi == E_RES_LAST) {
        cb_point(CB_S32, o.a[OA_S32], 4 * rp, T32);
    }
    cb_point(ocb, o.a[is16 ? OA_O16 : OA_O32], 4 * rp, is16 ? T16 : T32);

    const uint32_t n32 = (o.epi == E_RES || o.epi == E_RES_LAST) ? (2 * rp) : 0;
    for (uint32_t s = 0; s < o.np; ++s) {
        const uint32_t p = o.p0 + s;
        const uint32_t n16 = (o.epi == E_ROPE && p < 20) ? (4 * rp) : 0;
        if (n16) {
            cb_wait_front(CB_S16, n16);
        }
        if (n32) {
            cb_wait_front(CB_S32, n32);
        }
        tile_regs_acquire();
        if (n32) {
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                load(CB_S32, i, i);
            }
        }
        mm_k(rp, kt, pc, nq, s == 0);
        if (n16) {
            // Split-half RoPE (rp <= 3 -> DST 6, 7 free)
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t a = 2 * r, b = 2 * r + 1;
                load(CB_S16, 4 * r + 1, 6);  // sin0 (-sin)
                fmul(b, 6, 6);               // x1 * sin0
                load(CB_S16, 4 * r + 2, 7);  // cos1
                fmul(b, 7, b);               // x1 * cos1
                load(CB_S16, 4 * r + 3, 7);  // sin1 (+sin)
                fmul(a, 7, 7);               // x0 * sin1
                fadd(b, 7, b);               // out1
                load(CB_S16, 4 * r + 0, 7);  // cos0
                fmul(a, 7, a);               // x0 * cos0
                fadd(a, 6, a);               // out0
            }
        } else if (o.epi == E_SWIGLU) {
            silu_tile_init();
            for (uint32_t r = 0; r < rp; ++r) {
                silu_tile(2 * r + 1);
            }
            for (uint32_t r = 0; r < rp; ++r) {
                fmul(2 * r, 2 * r + 1, 2 * r);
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

SMOL_HOT void run_norm(const TOp& o) {
    cb_point(CB_X32, o.a[OA_X32], 10, T32);
    cb_point(CB_O16, o.a[OA_O16], 10, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG_V, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);

    cb_wait_front(CB_X32, 10);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < 10; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);

    cb_wait_front(CB_R, NCG_V);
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

    for (uint32_t k0 = 0; k0 < 10; k0 += 5) {
        tile_regs_acquire();
        fpu_mul_init(CB_X32, CB_SCR);
        for (uint32_t j = 0; j < 5; ++j) {
            fpu_mul(CB_X32, CB_SCR, k0 + j, 0, j);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O16, 5);
        tile_regs_wait();
        for (uint32_t j = 0; j < 5; ++j) {
            pack_to(j, CB_O16, j);
        }
        tile_regs_release();
        cb_push_back(CB_O16, 5);
    }
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_X32, 10);
}

SMOL_HOT void flash_part(uint32_t q_off, uint32_t t0, uint32_t n, uint32_t ss_addr, bool single) {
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
    // Add 2D mask directly onto DST 0..n-1 via FPU IDENT @ mask (zero temp DST slots -> supports n == 8!)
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

    if (!single) {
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
    }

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

    const uint32_t ocb = single ? CB_O16 : CB_OP;
    cb_reserve_back(ocb, V_HD);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SS, CB_KV);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            mm_f<ATT_FID>(CB_SS, CB_KV, i, KV_V + (t0 + i) * V_HD + d, d);
        }
    }
    if (single) {
        cb_wait_front(CB_PL, 1);
        load(CB_PL, 0, V_HD);
        cb_pop_front(CB_PL, 1);
        frecip(V_HD);
        for (uint32_t d = 0; d < V_HD; ++d) {
            fmul(d, V_HD, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < V_HD; ++d) {
        pack_to(d, ocb, d);
    }
    tile_regs_release();
    cb_push_back(ocb, V_HD);
    cb_pop_front(CB_SS, n);
}

SMOL_HOT void merge_parts(uint32_t np) {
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

SMOL_OS void run_attn(const TOp& o) {
    constexpr uint32_t NP = ceil_div(PT, 6);
    cb_point(CB_Q, o.a[OA_Q], V_GQA * V_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * PT * V_HD, T16);
    cb_point(CB_MSK, o.a[OA_MSK], PT, T16);
    cb_point(CB_SS, o.a[OA_SS], 8, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 2, T32);
    cb_point(CB_OP, o.a[OA_OP], 2 * NP * V_HD, T16);
    cb_point(CB_PM, o.a[OA_PM], 2 * NP, T16);
    cb_point(CB_D, o.a[OA_D], NP, T32);
    cb_point(CB_O16, o.a[OA_O16], 2 * V_HD, T16);

    cb_wait_front(CB_Q, V_GQA * V_HD);
    cb_wait_front(CB_KV, 2 * PT * V_HD);
    cb_wait_front(CB_MSK, PT);
    for (uint32_t hh = 0; hh < V_GQA; ++hh) {
        if constexpr (PT <= 8) {
            flash_part(hh * V_HD, 0, PT, o.a[OA_SS], true);
        } else {
            for (uint32_t t0 = 0; t0 < PT; t0 += 6) {
                const uint32_t n = (PT - t0 < 6) ? (PT - t0) : 6;
                flash_part(hh * V_HD, t0, n, o.a[OA_SS], false);
            }
            merge_parts(NP);
        }
    }
    cb_pop_front(CB_Q, V_GQA * V_HD);
    cb_pop_front(CB_KV, 2 * PT * V_HD);
    cb_pop_front(CB_MSK, PT);
}

SMOL_OS void run_embed(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], 10, T16);
    cb_point(CB_O32, o.a[OA_O32], 10, T32);
    cb_wait_front(CB_S16, 10);
    for (uint32_t t0 = 0; t0 < 10; t0 += 5) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 5; ++j) {
            load(CB_S16, t0 + j, j);
            fscale(j, EMB_SC);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O32, 5);
        tile_regs_wait();
        for (uint32_t j = 0; j < 5; ++j) {
            pack_to(j, CB_O32, j);
        }
        tile_regs_release();
        cb_push_back(CB_O32, 5);
    }
    cb_pop_front(CB_S16, 10);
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
