// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (SMOL_EXPERT) TRISC: Fused-RMSNorm 5-op/layer engine!
//   - Residual X_E stays permanently in static L1 CB_XRES on cores 0..22 (zero DRAM traffic!)
//   - K_IN2 / K_O / K_DOWN(kg=0) emit x_bf16 + sq_rowsum directly after residual update
//   - Hub core (NCOL-1, 9) computes rstd[0..RT-1] = rsqrt(sum_n sq_rowsum[n] / 720 + eps)
//   - K_QKV / K_GU / K_OUT apply exact scalar rstd in DST epilogue: rstd * (x @ W) == (x * rstd) @ W!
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
#include "se_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void se_exp_fast_init() {}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void se_exp21_fast() {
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

using namespace smol;
using namespace se;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t RT = get_compile_time_arg_val(CT_RT);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_ED = get_compile_time_arg_val(CT_INV_ED);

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

template <uint32_t CT_DIM>
SMOL_NOINL void mm_block(uint32_t in0, uint32_t wcb, uint32_t kt) {
    reconfig_data_format(wcb, in0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(in0, wcb, 0, CT_DIM, RT)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, CT_DIM, RT, kt)));
    for (uint32_t k = 0; k < kt; ++k) {
        UNPACK((llk_unpack_AB_matmul(in0, wcb, k, CT_DIM * k, CT_DIM, RT, kt)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, CT_DIM, RT)));
    }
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

struct TOp {
    uint32_t kind, layer, step, arg0, arg1;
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

// ONE-PASS residual + x^2 epilogue (no 2nd DST acquire! Hub runs FPU mm_f(CB_STAT, ONES)!)
SMOL_OS void finish_residual_and_sq(const TOp& o, bool pop_old_res) {
    cb_point(CB_O16, o.a[OA_O16], RT, T16);
    cb_point(CB_O32, o.a[OA_O32], RT, T32);
    for (uint32_t r = 0; r < RT; ++r) {
        fmul(r, r, RT + r);  // DST[RT + r] = x[r]^2
    }
    tile_regs_commit();
    if (pop_old_res) {
        cb_pop_front(CB_XRES, RT);
    }
    cb_reserve_back(CB_XRES, RT);
    cb_reserve_back(CB_O16, RT);
    cb_reserve_back(CB_O32, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_XRES, r);
        pack_to(r, CB_O16, r);
        pack_to(RT + r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_push_back(CB_O16, RT);
    cb_push_back(CB_O32, RT);
}

SMOL_HOT void run_hub_rstd(const TOp& o) {
    cb_point(CB_O32, o.a[OA_O32], RT, T32);
    cb_wait_front(CB_STAT, E_D * RT);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
    for (uint32_t n = 0; n < E_D; ++n) {
        for (uint32_t r = 0; r < RT; ++r) {
            mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, n * RT + r, CST_ONES, r);
        }
    }
    for (uint32_t r = 0; r < RT; ++r) {
        fscale(r, INV_ED);
    }
    binop_with_scalar_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        add_unary_tile(r, EPS_E);
    }
    rsqrt_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        rsqrt_tile(r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_O32, RT);
    cb_pop_front(CB_STAT, E_D * RT);
}

SMOL_OS void run_in1(const TOp& o) {
    const uint32_t icb = (o.step == 0) ? CB_X32 : CB_IN0;
    if (o.step == 0) {
        cb_point(CB_X32, o.a[OA_X32], RT, T32);
    } else {
        cb_point(CB_IN0, o.a[OA_IN0], RT, T16);
    }
    cb_point(CB_W16, o.a[OA_W], 1, T16);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O16, o.a[OA_O16], RT, T16);
    cb_wait_front(icb, RT);
    cb_wait_front(CB_W16, 1);
    cb_wait_front(CB_S16, 1);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_S16, 0, r);
    }
    mm_block<1>(icb, CB_W16, 1);
    silu_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        silu_tile(r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O16, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_O16, r);
    }
    tile_regs_release();
    cb_push_back(CB_O16, RT);
    cb_pop_front(icb, RT);
    cb_pop_front(CB_W16, 1);
    cb_pop_front(CB_S16, 1);
}

SMOL_OS void run_in2(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W16, o.a[OA_W], E_D, T16);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_wait_front(CB_IN0, RT * E_D);
    cb_wait_front(CB_W16, E_D);
    cb_wait_front(CB_S16, 1);
    if (o.arg1) {
        cb_wait_front(CB_XRES, RT);
    }
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_S16, 0, r);
    }
    mm_block<1>(CB_IN0, CB_W16, E_D);
    finish_residual_and_sq(o, o.arg1 != 0);
    cb_pop_front(CB_IN0, RT * E_D);
    cb_pop_front(CB_W16, E_D);
    cb_pop_front(CB_S16, 1);
}

SMOL_OS void run_qkv(const TOp& o) {
    const uint32_t h = o.arg0;
    const bool do_rope = (h < E_HQ + E_HKV);
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W8, o.a[OA_W], 2 * E_D, T8);
    cb_point(CB_O16, o.a[OA_O16], 2 * RT, T16);
    if (do_rope) {
        cb_point(CB_S16, o.a[OA_S16], 4 * RT, T16);
    }
    cb_wait_front(CB_IN0, RT * E_D);
    cb_wait_front(CB_RSTD, RT);
    cb_wait_front(CB_W8, 2 * E_D);
    if (do_rope) {
        cb_wait_front(CB_S16, 4 * RT);
    }
    tile_regs_acquire();
    mm_block<2>(CB_IN0, CB_W8, E_D);
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_RSTD, r, 6);
        fmul(2 * r, 6, 2 * r);
        fmul(2 * r + 1, 6, 2 * r + 1);
    }
    if (do_rope) {
        for (uint32_t r = 0; r < RT; ++r) {
            const uint32_t a = 2 * r, b = 2 * r + 1;
            load(CB_S16, 4 * r + 1, 6);
            fmul(b, 6, 6);
            load(CB_S16, 4 * r + 2, 7);
            fmul(b, 7, b);
            load(CB_S16, 4 * r + 3, 7);
            fmul(a, 7, 7);
            fadd(b, 7, b);
            load(CB_S16, 4 * r + 0, 7);
            fmul(a, 7, a);
            fadd(a, 6, a);
        }
    }
    tile_regs_commit();
    cb_reserve_back(CB_O16, 2 * RT);
    tile_regs_wait();
    for (uint32_t i = 0; i < 2 * RT; ++i) {
        pack_to(i, CB_O16, i);
    }
    tile_regs_release();
    cb_push_back(CB_O16, 2 * RT);
    cb_pop_front(CB_IN0, RT * E_D);
    cb_pop_front(CB_RSTD, RT);
    cb_pop_front(CB_W8, 2 * E_D);
    if (do_rope) {
        cb_pop_front(CB_S16, 4 * RT);
    }
}

SMOL_HOT void flash_part(uint32_t nkt, uint32_t t0, uint32_t n, uint32_t ss_addr, bool single) {
    const uint32_t kv_v = nkt * E_HD;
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
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::se_exp_fast_init));
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, se_exp21_fast, (DST_ACCUM_MODE), i, VectorMode::RC));
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_reserve_back(CB_SS, n);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, CB_SS, i);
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
    cb_reserve_back(ocb, E_HD);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SS, CB_KV);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_SS, CB_KV, i, kv_v + (t0 + i) * E_HD + d, d);
        }
    }
    if (single) {
        cb_wait_front(CB_PL, 1);
        load(CB_PL, 0, E_HD);
        cb_pop_front(CB_PL, 1);
        frecip(E_HD);
        for (uint32_t d = 0; d < E_HD; ++d) {
            fmul(d, E_HD, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, ocb, d);
    }
    tile_regs_release();
    cb_push_back(ocb, E_HD);
    cb_pop_front(CB_SS, n);
}

SMOL_HOT void merge_parts(uint32_t np) {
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

SMOL_OS void run_attn(const TOp& o) {
    const uint32_t nkt = o.arg0;
    const uint32_t np = ceil_div(nkt, 6);
    cb_point(CB_Q, o.a[OA_Q], E_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * nkt * E_HD, T16);
    cb_point(CB_MSK, o.a[OA_MSK], nkt, T16);
    cb_point(CB_SS, o.a[OA_SS], 8, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 2, T32);
    cb_point(CB_OP, o.a[OA_OP], 2 * np * E_HD, T16);
    cb_point(CB_PM, o.a[OA_PM], 2 * np, T16);
    cb_point(CB_D, o.a[OA_D], np, T32);
    cb_point(CB_O16, o.a[OA_O16], E_HD, T16);

    cb_wait_front(CB_Q, E_HD);
    cb_wait_front(CB_KV, 2 * nkt * E_HD);
    cb_wait_front(CB_MSK, nkt);
    if (nkt <= 8) {
        flash_part(nkt, 0, nkt, o.a[OA_SS], true);
    } else {
        for (uint32_t t0 = 0; t0 < nkt; t0 += 6) {
            const uint32_t n = (nkt - t0 < 6) ? (nkt - t0) : 6;
            flash_part(nkt, t0, n, o.a[OA_SS], false);
        }
        merge_parts(np);
    }
    cb_pop_front(CB_Q, E_HD);
    cb_pop_front(CB_KV, 2 * nkt * E_HD);
    cb_pop_front(CB_MSK, nkt);
}

SMOL_OS void run_o(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_NQ, T16);
    cb_point(CB_W8, o.a[OA_W], E_NQ, T8);
    cb_wait_front(CB_IN0, RT * E_NQ);
    cb_wait_front(CB_W8, E_NQ);
    cb_wait_front(CB_XRES, RT);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_XRES, r, r);
    }
    mm_block<1>(CB_IN0, CB_W8, E_NQ);
    finish_residual_and_sq(o, true);
    cb_pop_front(CB_IN0, RT * E_NQ);
    cb_pop_front(CB_W8, E_NQ);
}

SMOL_OS void run_gu(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W8, o.a[OA_W], 2 * E_D, T8);
    cb_point(CB_O16, o.a[OA_O16], RT, T16);
    cb_wait_front(CB_IN0, RT * E_D);
    cb_wait_front(CB_RSTD, RT);
    cb_wait_front(CB_W8, 2 * E_D);
    tile_regs_acquire();
    mm_block<2>(CB_IN0, CB_W8, E_D);
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_RSTD, r, 6);
        fmul(2 * r, 6, 2 * r);
        fmul(2 * r + 1, 6, 2 * r + 1);
    }
    silu_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        silu_tile(2 * r + 1);
    }
    for (uint32_t r = 0; r < RT; ++r) {
        fmul(2 * r, 2 * r + 1, 2 * r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O16, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(2 * r, CB_O16, r);
    }
    tile_regs_release();
    cb_push_back(CB_O16, RT);
    cb_pop_front(CB_IN0, RT * E_D);
    cb_pop_front(CB_RSTD, RT);
    cb_pop_front(CB_W8, 2 * E_D);
}

SMOL_OS void run_down(const TOp& o) {
    const uint32_t kg = o.arg0;
    cb_point(CB_IN0, o.a[OA_IN0], RT * DOWN_K, T16);
    cb_point(CB_W8, o.a[OA_W], DOWN_K, T8);
    cb_wait_front(CB_IN0, RT * DOWN_K);
    cb_wait_front(CB_W8, DOWN_K);
    if (kg == 0) {
        cb_point(CB_PART, o.a[OA_PART], (DOWN_KG - 1) * RT, T32);
        cb_wait_front(CB_XRES, RT);
    }
    tile_regs_acquire();
    if (kg == 0) {
        for (uint32_t r = 0; r < RT; ++r) {
            load(CB_XRES, r, r);
        }
    }
    mm_block<1>(CB_IN0, CB_W8, DOWN_K);
    if (kg == 0) {
        cb_wait_front(CB_PART, (DOWN_KG - 1) * RT);
        for (uint32_t p = 0; p < DOWN_KG - 1; ++p) {
            for (uint32_t r = 0; r < RT; ++r) {
                load(CB_PART, p * RT + r, 7);
                fadd(r, 7, r);
            }
        }
        finish_residual_and_sq(o, true);
        cb_pop_front(CB_PART, (DOWN_KG - 1) * RT);
    } else {
        tile_regs_commit();
        cb_point(CB_O32, o.a[OA_O32], RT, T32);
        cb_reserve_back(CB_O32, RT);
        tile_regs_wait();
        for (uint32_t r = 0; r < RT; ++r) {
            pack_to(r, CB_O32, r);
        }
        tile_regs_release();
        cb_push_back(CB_O32, RT);
    }
    cb_pop_front(CB_IN0, RT * DOWN_K);
    cb_pop_front(CB_W8, DOWN_K);
}

SMOL_OS void run_out(const TOp& o, uint32_t dt_bits) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W16, o.a[OA_W], E_D, T16);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_S32, o.a[OA_S32], RT, T32);
    cb_point(CB_O32, o.a[OA_O32], RT, T32);
    cb_point(CB_O16, o.a[OA_O16], RT, T16);

    cb_wait_front(CB_IN0, RT * E_D);
    cb_wait_front(CB_RSTD, RT);
    cb_wait_front(CB_W16, E_D);
    cb_wait_front(CB_S16, 1);
    cb_wait_front(CB_S32, RT);
    tile_regs_acquire();
    mm_block<1>(CB_IN0, CB_W16, E_D);
    load(CB_S16, 0, 7);
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_RSTD, r, 6);
        fmul(r, 6, r);
        fadd(r, 7, r);
        fscale(r, dt_bits);
        load(CB_S32, r, RT + r);
        fadd(r, RT + r, r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, RT);
    cb_reserve_back(CB_O16, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_O32, r);
        pack_to(r, CB_O16, r);
    }
    tile_regs_release();
    cb_push_back(CB_O32, RT);
    cb_push_back(CB_O16, RT);
    cb_pop_front(CB_IN0, RT * E_D);
    cb_pop_front(CB_RSTD, RT);
    cb_pop_front(CB_W16, E_D);
    cb_pop_front(CB_S16, 1);
    cb_pop_front(CB_S32, RT);
}

}  // namespace

void kernel_main() {
    const uint32_t num_steps = get_common_arg_val<uint32_t>(C_NUM_STEPS);
    const uint32_t dt_bits = get_common_arg_val<uint32_t>(C_DT_BITS);
    const uint32_t lin = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
    TOp o;
    for (uint32_t step = 0; step < num_steps; ++step) {
        for (uint32_t op = 0; op < N_OPS_STEP; ++op) {
            read_opd(o);
            switch (o.kind) {
                case K_IN1: run_in1(o); break;
                case K_IN2: run_in2(o); break;
                case K_QKV: run_qkv(o); break;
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
    // Drain CB_XRES on owner cores so Metal trace replay starts clean!
    if (lin < E_D) {
        cb_wait_front(CB_XRES, RT);
        cb_pop_front(CB_XRES, RT);
    }
    cb_pop_front(CB_CONST, CST_N);
}
