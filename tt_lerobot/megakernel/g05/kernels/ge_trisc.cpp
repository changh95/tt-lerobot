// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (G05_EXPERT) TRISC:
//   - Permanent-L1 2-slot residual CB_XRES on cores 0..31 (zero DRAM X_E traffic!)
//   - Exact FP32 AdaRMS (scale, shift, gate) + Hub rstd
//   - Q-gate (sigmoid), QK-norm, partial RoPE (first 64/256 dims), 18 self-only + 6 cross+self Attn layers
//   - SwiGLU MLP + Euler integration with action_dim_is_pad mask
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
#include "ge_defs.hpp"

using namespace g05;
using namespace ge;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);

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

template <uint32_t CT_DIM>
G05_NOINL void mm_block(uint32_t in0, uint32_t wcb, uint32_t kt, uint32_t w_off = 0) {
    reconfig_data_format(wcb, in0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(in0, wcb, 0, CT_DIM, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, CT_DIM, 1, kt)));
    for (uint32_t k = 0; k < kt; ++k) {
        UNPACK((llk_unpack_AB_matmul(in0, wcb, k, w_off + CT_DIM * k, CT_DIM, 1, kt)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, CT_DIM, 1)));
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
G05_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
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

struct TOp {
    uint32_t kind, layer, step, arg0, arg1;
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

G05_HOT void run_hub_rstd(const TOp& o) {
    constexpr uint32_t INV_1024 = 0x3A800000u;  // exact 1.0f / 1024.0f
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    cb_wait_front(CB_STAT, E_D);
    cb_reserve_back(CB_O32, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
    for (uint32_t n = 0; n < E_D; ++n) {
        mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, n, CST_ONES, 0);
    }
    fscale(0, INV_1024);
    fadd_scalar(0, EPS_E);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);
    cb_pop_front(CB_STAT, E_D);
}

G05_OS void run_in(const TOp& o) {
    cb_point(CB_X32, o.a[OA_X32], 1, T32);
    cb_point(CB_W16, o.a[OA_W], 1, T16);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    cb_wait_front(CB_X32, 1);
    cb_wait_front(CB_W16, 1);
    cb_wait_front(CB_S16, 1);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_acquire();
    load(CB_S16, 0, 0);
    mm_block<1>(CB_X32, CB_W16, 1);
    fmul(0, 0, 1);  // DST[1] = x^2
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(1, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_O32, 1);
    cb_pop_front(CB_X32, 1);
    cb_pop_front(CB_W16, 1);
    cb_pop_front(CB_S16, 1);
}

G05_OS void run_adanorm(const TOp& o) {
    const bool pop_xres = (o.arg0 != 0);
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_O16, o.a[OA_O16], 1, T16);
    cb_wait_front(CB_XRES, 1);
    cb_wait_front(CB_RSTD, 1);
    cb_wait_front(CB_S16, 2);
    cb_reserve_back(CB_O16, 1);
    tile_regs_acquire();
    load(CB_XRES, 0, 0);
    load(CB_RSTD, 0, 1);
    fmul(0, 1, 0);        // x * rstd
    load(CB_S16, 0, 1);   // 1 + scale
    fmul(0, 1, 0);
    load(CB_S16, 1, 1);   // shift
    fadd(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);
    cb_pop_front(CB_RSTD, 1);
    cb_pop_front(CB_S16, 2);
    if (pop_xres) {
        cb_pop_front(CB_XRES, 1);
    }
}

G05_OS void run_qkv(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], E_D, T16);
    cb_point(CB_W8, o.a[OA_W], 64, T8);
    cb_point(CB_O16, o.a[OA_O16], 2, T16);
    cb_wait_front(CB_IN0, E_D);
    cb_wait_front(CB_W8, 64);
    cb_reserve_back(CB_O16, 2);
    tile_regs_acquire();
    mm_block<2>(CB_IN0, CB_W8, E_D);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_O16, 0);
    pack_to(1, CB_O16, 1);
    tile_regs_release();
    cb_push_back(CB_O16, 2);
    cb_pop_front(CB_IN0, E_D);
    cb_pop_front(CB_W8, 64);
}

G05_HOT void run_qknorm(const TOp& o) {
    constexpr uint32_t INV_256 = 0x3B800000u;
    cb_point(CB_Q, o.a[OA_Q], E_HD, T16);
    cb_point(CB_S16, o.a[OA_S16], E_HD + 4, T16);
    cb_point(CB_IR, o.a[OA_IR], 1, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 1, T32);
    cb_point(CB_O16, o.a[OA_O16], E_HD, T16);

    cb_wait_front(CB_Q, E_HD);
    cb_wait_front(CB_S16, E_HD + 4);

    cb_reserve_back(CB_IR, 1);
    tile_regs_acquire();
    mul_acc_init(CB_Q, CB_Q);
    for (uint32_t d = 0; d < E_HD; ++d) {
        mul_acc(CB_Q, CB_Q, d, d, 0);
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
    fscale(0, INV_256);
    fadd_scalar(0, EPS_E);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);
    cb_pop_front(CB_IR, 1);

    // First 4 tiles (0..3) + partial split-half RoPE on tiles 0 & 1
    cb_reserve_back(CB_O16, 4);
    tile_regs_acquire();
    fpu_mul_init(CB_Q, CB_SCR);
    for (uint32_t d = 0; d < 4; ++d) {
        fpu_mul(CB_Q, CB_SCR, d, 0, d);
    }
    for (uint32_t d = 0; d < 4; ++d) {
        load(CB_S16, d, 6);
        fmul(d, 6, d);
    }
    load(CB_S16, E_HD + 1, 6);  // sin0 (-sin)
    fmul(1, 6, 6);
    load(CB_S16, E_HD + 2, 7);  // cos1
    fmul(1, 7, 1);
    load(CB_S16, E_HD + 3, 7);  // sin1 (+sin)
    fmul(0, 7, 7);
    fadd(1, 7, 1);
    load(CB_S16, E_HD + 0, 7);  // cos0
    fmul(0, 7, 0);
    fadd(0, 6, 0);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < 4; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, 4);

    // Last 4 tiles (4..7) unrotated
    cb_reserve_back(CB_O16, 4);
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
    tile_regs_wait();
    for (uint32_t d = 0; d < 4; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, 4);

    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_Q, E_HD);
    cb_pop_front(CB_S16, E_HD + 4);
}

// Single-pass exact FlashAttention (nkt <= 8) + fused `* sigmoid(Gate)`
G05_HOT void attn_single(uint32_t nkt, bool has_mask) {
    const uint32_t kv_v = nkt * E_HD;
    cb_reserve_back(CB_SS, nkt);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
    for (uint32_t i = 0; i < nkt; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_KV, d, i * E_HD + d, i);
        }
    }
    if (has_mask) {
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK);
        for (uint32_t i = 0; i < nkt; ++i) {
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK, CST_IDENT, i, i);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < nkt; ++i) {
        pack_to(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, nkt);
    cb_wait_front(CB_SS, nkt);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < nkt; ++i) {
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
    exp_tile_init<false>();
    tile_regs_acquire();
    for (uint32_t i = 0; i < nkt; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        exp_tile<false>(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, nkt);
    cb_reserve_back(CB_SS, nkt);
    tile_regs_wait();
    for (uint32_t i = 0; i < nkt; ++i) {
        pack_to(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, nkt);
    cb_wait_front(CB_SS, nkt);
    cb_pop_front(CB_M, 1);

    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
    for (uint32_t i = 0; i < nkt; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    frecip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);
    cb_wait_front(CB_PL, 1);

    for (uint32_t d0 = 0; d0 < E_HD; d0 += 4) {
        cb_reserve_back(CB_O16, 4);
        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_SS, CB_KV);
        for (uint32_t i = 0; i < nkt; ++i) {
            for (uint32_t j = 0; j < 4; ++j) {
                mm_f<ATT_FID>(CB_SS, CB_KV, i, kv_v + i * E_HD + d0 + j, j);
            }
        }
        load(CB_PL, 0, 4);
        for (uint32_t j = 0; j < 4; ++j) {
            fmul(j, 4, j);
        }
        for (uint32_t j = 0; j < 4; ++j) {
            load(CB_Q, E_HD + d0 + j, 4 + j);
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
    cb_pop_front(CB_SS, nkt);
}

// 2-chunk exact FlashAttention merge for PT == 8 (nkt == 9 = 5 + 4) + fused `* sigmoid(Gate)`
// CB_SS has size 10: p=0 pushes 5+5=10 (wraps to 0), p=1 pushes 4+4=8 <= 10 (zero mid-op cb_point!)
G05_HOT void attn_chunked_9() {
    constexpr uint32_t nkt = 9;
    constexpr uint32_t kv_v = nkt * E_HD;
    const uint32_t starts[2] = {0, 5};
    const uint32_t lens[2] = {5, 4};

    for (uint32_t p = 0; p < 2; ++p) {
        const uint32_t t0 = starts[p], n = lens[p];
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

        for (uint32_t d0 = 0; d0 < E_HD; d0 += 4) {
            cb_reserve_back(CB_OP, 4);
            tile_regs_acquire();
            mm_init_f<ATT_FID>(CB_SS, CB_KV);
            for (uint32_t i = 0; i < n; ++i) {
                for (uint32_t j = 0; j < 4; ++j) {
                    mm_f<ATT_FID>(CB_SS, CB_KV, i, kv_v + (t0 + i) * E_HD + d0 + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_to(j, CB_OP, j);
            }
            tile_regs_release();
            cb_push_back(CB_OP, 4);
        }
        cb_pop_front(CB_SS, n);
    }

    // Merge 2 parts
    cb_wait_front(CB_OP, 2 * E_HD);
    cb_wait_front(CB_PM, 2);
    cb_wait_front(CB_PL, 2);
    cb_reserve_back(CB_D, 2);
    tile_regs_acquire();
    load(CB_PM, 0, 0);
    load(CB_PM, 1, 1);
    fmax(0, 1, 0);
    load(CB_PM, 0, 1);
    fsub(1, 0, 1);
    fexp(1);
    load(CB_PM, 1, 2);
    fsub(2, 0, 2);
    fexp(2);
    load(CB_PL, 0, 0);
    fmul(0, 1, 0);
    load(CB_PL, 1, 7);
    fmul(7, 2, 7);
    fadd(0, 7, 0);
    frecip(0);
    fmul(1, 0, 1);
    fmul(2, 0, 2);
    load(CB_CONST, CST_IDENT, 0);
    fmul(1, 0, 1);
    fmul(2, 0, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(1, CB_D, 0);
    pack_to(2, CB_D, 1);
    tile_regs_release();
    cb_push_back(CB_D, 2);
    cb_wait_front(CB_D, 2);

    for (uint32_t d0 = 0; d0 < E_HD; d0 += 4) {
        cb_reserve_back(CB_O16, 4);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_D, CB_OP);
        for (uint32_t p = 0; p < 2; ++p) {
            for (uint32_t j = 0; j < 4; ++j) {
                mm_f<MathFidelity::HiFi4>(CB_D, CB_OP, p, p * E_HD + d0 + j, j);
            }
        }
        for (uint32_t j = 0; j < 4; ++j) {
            load(CB_Q, E_HD + d0 + j, 4 + j);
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
    cb_pop_front(CB_D, 2);
    cb_pop_front(CB_OP, 2 * E_HD);
    cb_pop_front(CB_PM, 2);
    cb_pop_front(CB_PL, 2);
}

G05_OS void run_attn(const TOp& o) {
    const uint32_t nkt = o.arg0;
    const bool has_mask = (o.arg1 != 0);
    const uint32_t np = (nkt <= 8) ? 1 : 2;
    cb_point(CB_Q, o.a[OA_Q], 2 * E_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * nkt * E_HD, T16);
    if (has_mask) {
        cb_point(CB_MSK, o.a[OA_MSK], nkt, T16);
    }
    cb_point(CB_SS, o.a[OA_SS], (nkt <= 8) ? nkt : 10, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 2, T32);
    cb_point(CB_OP, o.a[OA_OP], 2 * np * E_HD, T16);
    cb_point(CB_PM, o.a[OA_PM], 2 * np, T16);
    cb_point(CB_D, o.a[OA_D], np, T32);
    cb_point(CB_O16, o.a[OA_O16], E_HD, T16);

    cb_wait_front(CB_Q, 2 * E_HD);
    cb_wait_front(CB_KV, 2 * nkt * E_HD);
    if (has_mask) {
        cb_wait_front(CB_MSK, nkt);
    }
    if (nkt <= 8) {
        attn_single(nkt, has_mask);
    } else {
        attn_chunked_9();
    }
    cb_pop_front(CB_Q, 2 * E_HD);
    cb_pop_front(CB_KV, 2 * nkt * E_HD);
    if (has_mask) {
        cb_pop_front(CB_MSK, nkt);
    }
}

G05_OS void run_o(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], E_NQ, T16);
    cb_point(CB_W8, o.a[OA_W], E_NQ, T8);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    cb_wait_front(CB_IN0, E_NQ);
    cb_wait_front(CB_W8, E_NQ);
    cb_wait_front(CB_S16, 1);
    cb_wait_front(CB_XRES, 1);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_acquire();
    mm_block<1>(CB_IN0, CB_W8, E_NQ);
    load(CB_S16, 0, 1);    // gate1
    fmul(0, 1, 0);
    load(CB_XRES, 0, 1);   // residual
    fadd(0, 1, 0);
    fmul(0, 0, 1);         // x^2
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(1, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_pop_front(CB_XRES, 1);
    cb_push_back(CB_O32, 1);
    cb_pop_front(CB_IN0, E_NQ);
    cb_pop_front(CB_W8, E_NQ);
    cb_pop_front(CB_S16, 1);
}

G05_OS void run_gu(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], E_D, T16);
    cb_point(CB_W8, o.a[OA_W], 128, T8);
    cb_point(CB_O16, o.a[OA_O16], 2, T16);
    cb_wait_front(CB_IN0, E_D);
    cb_wait_front(CB_W8, 128);
    cb_reserve_back(CB_O16, 2);
    for (uint32_t j = 0; j < 2; ++j) {
        tile_regs_acquire();
        mm_block<2>(CB_IN0, CB_W8, E_D, j * 64);
        silu_tile_init();
        silu_tile(1);
        fmul(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_O16, j);
        tile_regs_release();
    }
    cb_push_back(CB_O16, 2);
    cb_pop_front(CB_IN0, E_D);
    cb_pop_front(CB_W8, 128);
}

G05_OS void run_down(const TOp& o) {
    const uint32_t kg = o.arg0;
    cb_point(CB_IN0, o.a[OA_IN0], DOWN_K, T16);
    cb_point(CB_W8, o.a[OA_W], DOWN_K, T8);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    cb_wait_front(CB_IN0, DOWN_K);
    cb_wait_front(CB_W8, DOWN_K);
    if (kg == 0) {
        cb_point(CB_S16, o.a[OA_S16], 1, T16);
        cb_point(CB_PART, o.a[OA_PART], 1, T32);
        cb_wait_front(CB_S16, 1);
        cb_wait_front(CB_XRES, 1);
        cb_wait_front(CB_PART, 1);
        cb_reserve_back(CB_XRES, 1);
        cb_reserve_back(CB_O32, 1);
        tile_regs_acquire();
        load(CB_PART, 0, 0);
        mm_block<1>(CB_IN0, CB_W8, DOWN_K);
        load(CB_S16, 0, 1);   // gate2
        fmul(0, 1, 0);
        load(CB_XRES, 0, 1);  // residual
        fadd(0, 1, 0);
        fmul(0, 0, 1);        // x^2
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        pack_to(1, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
        cb_pop_front(CB_XRES, 1);
        cb_push_back(CB_O32, 1);
        cb_pop_front(CB_PART, 1);
        cb_pop_front(CB_S16, 1);
    } else {
        cb_reserve_back(CB_O32, 1);
        tile_regs_acquire();
        mm_block<1>(CB_IN0, CB_W8, DOWN_K);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
    }
    cb_pop_front(CB_IN0, DOWN_K);
    cb_pop_front(CB_W8, DOWN_K);
}

G05_OS void run_out(const TOp& o, uint32_t dt_bits) {
    cb_point(CB_IN0, o.a[OA_IN0], E_D, T16);
    cb_point(CB_W16, o.a[OA_W], E_D, T16);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_S32, o.a[OA_S32], 2, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    cb_wait_front(CB_IN0, E_D);
    cb_wait_front(CB_W16, E_D);
    cb_wait_front(CB_S16, 1);
    cb_wait_front(CB_S32, 2);
    cb_reserve_back(CB_O32, 1);
    tile_regs_acquire();
    load(CB_S16, 0, 0);  // b_out
    mm_block<1>(CB_IN0, CB_W16, E_D);
    fscale(0, dt_bits);  // dt * v_t
    load(CB_S32, 0, 1);  // x_t
    fadd(0, 1, 0);       // x_t + dt * v_t
    load(CB_S32, 1, 1);  // dim_valid_mask (zeros padded action dims!)
    fmul(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);
    cb_pop_front(CB_IN0, E_D);
    cb_pop_front(CB_W16, E_D);
    cb_pop_front(CB_S16, 1);
    cb_pop_front(CB_S32, 2);
}

}  // namespace

void kernel_main() {
    const uint32_t num_steps = get_common_arg_val<uint32_t>(C_NUM_STEPS);
    const uint32_t dt_bits = get_common_arg_val<uint32_t>(C_DT_BITS);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_BASIC_N);
    TOp o;
    for (uint32_t step = 0; step < num_steps; ++step) {
        for (uint32_t op = 0; op < N_OPS_STEP; ++op) {
            read_opd(o);
            switch (o.kind) {
                case K_IN: run_in(o); break;
                case K_ADANORM: run_adanorm(o); break;
                case K_QKV: run_qkv(o); break;
                case K_QKNORM: run_qknorm(o); break;
                case K_ATTN: run_attn(o); break;
                case K_O: run_o(o); break;
                case K_GU: run_gu(o); break;
                case K_DOWN: run_down(o); break;
                case K_OUT: run_out(o, dt_bits); break;
                case K_HUB_RSTD: run_hub_rstd(o); break;
                default: break;
            }
        }
    }
    cb_pop_front(CB_CONST, CST_BASIC_N);
}
