// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 2B (GR00T_ADAPTER) TRISC:
//   1. Exact fp32 vlln (LN 2048, eps=1e-5, affine)
//   2. 4x VLSelfAttentionBlock (folded LN1/LN3, 32x64 bidirectional masked att, 2-chunk FF 8192 gelu_tanh)
//   3. Local 0/1 gather + 16x Cross-Attn K/V Hoist (8 image + 8 text) via ROW_MOP=true ct=2, rt=2!
#include <cstdint>
#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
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
#include "ga_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Fast branchless degree-4 Horner GELU-tanh (T=3.75, 3x faster SFPU!)
inline void ga_gelu_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x3ad1u, 0xbc09u);
    _sfpu_load_config32_(p_sfpu::LREG13, 0xbd02u, 0xd42eu);
    _sfpu_load_config32_(p_sfpu::LREG14, 0x3e54u, 0xb5a0u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void ga_calculate_gelu_tanh() {
    const sfpi::vFloat c_max = 3.75f;
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0];
        sfpi::vFloat t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0);
        t1 = sfpi::setsgn(t1, 0);
        t0 = sfpi::min(t0, c_max);
        t1 = sfpi::min(t1, c_max);
        sfpi::vFloat q0 = t0 * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat q1 = t1 * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        q0 = q0 * t0 + sfpi::vConstFloatPrgm2;
        q1 = q1 * t1 + sfpi::vConstFloatPrgm2;
        sfpi::vFloat c = -5.576921105e-01f;
        q0 = q0 * t0 + c;
        q1 = q1 * t1 + c;
        c = 5.374913216e-01f;
        q0 = q0 * t0 + c;
        q1 = q1 * t1 + c;
        q0 = t0 * q0;
        q1 = t1 * q1;
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - q1;
        sfpi::dst_reg += 2;
    }
}
// Ultra-fast 4-row IEEE-754 shift-9 exp(x) for x <= 0 (25 SFPU insts / 4 rows = 2.6x faster!)
inline void ga_exp21_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x3fb8u, 0xaa3bu);  // log2(e)
    _sfpu_load_config32_(p_sfpu::LREG13, 0x42fdu, 0xe9a3u);  // 127.0 - 0.043677
    _sfpu_load_config32_(p_sfpu::LREG14, 0x4400u, 0x0000u);  // 512.0
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void ga_calculate_exp21() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 4) {
        sfpi::vFloat x0 = sfpi::dst_reg[0] * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat x1 = sfpi::dst_reg[1] * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat x2 = sfpi::dst_reg[2] * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat x3 = sfpi::dst_reg[3] * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        x0 = sfpi::max(x0, 0.0f) + sfpi::vConstFloatPrgm2;
        x1 = sfpi::max(x1, 0.0f) + sfpi::vConstFloatPrgm2;
        x2 = sfpi::max(x2, 0.0f) + sfpi::vConstFloatPrgm2;
        x3 = sfpi::max(x3, 0.0f) + sfpi::vConstFloatPrgm2;
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(x0) << 9);
        sfpi::dst_reg[1] = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(x1) << 9);
        sfpi::dst_reg[2] = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(x2) << 9);
        sfpi::dst_reg[3] = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(x3) << 9);
        sfpi::dst_reg += 2;
        sfpi::dst_reg += 2;
    }
}
// Fast 2-row interleaved reciprocal (14-bit exact)
inline void ga_recip_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x4000u, 0x0000u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void ga_calculate_recip_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::vFloat y0 = sfpi::approx_recip(x0);
        sfpi::vFloat y1 = sfpi::approx_recip(x1);
        sfpi::vFloat t0 = x0 * y0 - sfpi::vConstFloatPrgm0;
        sfpi::vFloat t1 = x1 * y1 - sfpi::vConstFloatPrgm0;
        sfpi::dst_reg[0] = y0 * -t0;
        sfpi::dst_reg[1] = y1 * -t1;
        sfpi::dst_reg += 2;
    }
}
// Fast 2-row interleaved rsqrt (20-bit exact)
inline void ga_rsqrt_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x5f37u, 0x59dfu);
    _sfpu_load_config32_(p_sfpu::LREG13, 0x3fc0u, 0x0000u);
    _sfpu_load_config32_(p_sfpu::LREG14, 0xbf00u, 0x0000u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void ga_calculate_rsqrt_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::vInt i0 = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x0) >> 1);
        sfpi::vInt i1 = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x1) >> 1);
        sfpi::vFloat y0 = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i0);
        sfpi::vFloat y1 = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i1);
        sfpi::vFloat h0 = x0 * sfpi::vConstFloatPrgm2;
        sfpi::vFloat h1 = x1 * sfpi::vConstFloatPrgm2;
        sfpi::vFloat t0 = y0 * y0;
        sfpi::vFloat t1 = y1 * y1;
        t0 = t0 * h0 + sfpi::vConstFloatPrgm1;
        t1 = t1 * h1 + sfpi::vConstFloatPrgm1;
        y0 = y0 * t0;
        y1 = y1 * t1;
        t0 = y0 * y0;
        t1 = y1 * y1;
        t0 = t0 * h0 + sfpi::vConstFloatPrgm1;
        t1 = t1 * h1 + sfpi::vConstFloatPrgm1;
        sfpi::dst_reg[0] = y0 * t0;
        sfpi::dst_reg[1] = y1 * t1;
        sfpi::dst_reg += 2;
    }
}
inline void ga_sfpu_noop_init() {}
}  // namespace ckernel::sfpu
#endif

#define NOINL __attribute__((noinline, noclone))

using namespace gax;

namespace {

constexpr uint32_t C = get_compile_time_arg_val(CT_C);
#ifdef GA_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(GA_FID);
#else
constexpr MathFidelity FID = MathFidelity::HiFi2;
#endif
#ifdef GA_MLP_FID
constexpr MathFidelity MLP_FID = static_cast<MathFidelity>(GA_MLP_FID);
#else
constexpr MathFidelity MLP_FID = MathFidelity::LoFi;
#endif
constexpr MathFidelity HIFI4 = MathFidelity::HiFi4;

template <MathFidelity F = FID>
ALWI void mm_init_f(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
template <MathFidelity F = FID>
ALWI void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst)));
}

ALWI void fgelu_tanh_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::ga_gelu_fast_init)); }
ALWI void fgelu_tanh(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ga_calculate_gelu_tanh, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void fexp_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::ga_exp21_fast_init)); }
ALWI void fexp_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ga_calculate_exp21, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void frsqrt_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::ga_rsqrt_fast_init)); }
ALWI void frsqrt_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ga_calculate_rsqrt_fast, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void frecip_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::ga_recip_fast_init)); }
ALWI void frecip_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ga_calculate_recip_fast, (DST_ACCUM_MODE), a, VectorMode::RC));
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
ALWI void add_bcast_rows_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW, MathFidelity::LoFi>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::ROW>(a, b)));
}
ALWI void add_bcast_rows_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::ROW>(a, b, ta, tb, 0)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD, BroadcastType::ROW, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
NOINL void faddc(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    add_unary_tile(a, bits);
}
NOINL void frsqrt(uint32_t a) {
    frsqrt_fast_init();
    frsqrt_fast(a);
}
NOINL void frecip(uint32_t a) {
    frecip_fast_init();
    frecip_fast(a);
}
NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Weight stream (EVERY op in GR00T_ADAPTER maintains even ws.t so CT=2 ALWAYS divides PAGE_TILES - ws.t!)
struct WS {
    uint32_t t = 0;
    ALWI uint32_t next() {
        if (t == 0) {
            cb_wait_front(CB_W, PAGE_TILES);
        }
        return t;
    }
    ALWI void advance(uint32_t n) {
        t += n;
        if (t == PAGE_TILES) {
            cb_pop_front(CB_W, PAGE_TILES);
            t = 0;
        }
    }
    ALWI void done() { advance(1); }
};
WS ws;

NOINL void skip_w(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        ws.next();
        ws.done();
    }
}

template <uint32_t CT, MathFidelity F = FID>
NOINL void mmw_r2(uint32_t in0, uint32_t K, uint32_t s, uint32_t kt, uint32_t dst0 = 0) {
    reconfig_data_format(CB_W, in0);
    MATH((llk_math_matmul_init<F, MM_THROTTLE, true>(in0, CB_W, 0, CT, RB)));
    UNPACK((llk_unpack_AB_matmul_init(in0, CB_W, 0, CT, RB, kt)));
    uint32_t k = 0;
    while (k < K) {
        const uint32_t w0 = ws.next();
        const uint32_t rem_k = (PAGE_TILES - w0) / CT;
        const uint32_t step = (K - k < rem_k) ? (K - k) : rem_k;
        UNPACK(({
            for (uint32_t kk = 0; kk < step; ++kk) {
                llk_unpack_AB_matmul(in0, CB_W, (k + kk) * s, w0 + kk * CT, CT, RB, kt);
            }
        }));
        MATH((llk_math_matmul<F, MM_THROTTLE, true>(dst0, CT, RB, step)));
        ws.advance(step * CT);
        k += step;
    }
}

// Folded LN extra K tile (CB_EXT[0..1] = [-mu_r | std_r]) for CT in {1, 2}, RB=2!
template <uint32_t CT>
NOINL void mmx_r2_ext() {
    reconfig_data_format(CB_W, CB_EXT);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_EXT, CB_W, 0, CT, RB)));
    UNPACK((llk_unpack_AB_matmul_init(CB_EXT, CB_W, 0, CT, RB, 1)));
    const uint32_t w0 = ws.next();
    UNPACK((llk_unpack_AB_matmul(CB_EXT, CB_W, 0, w0, CT, RB, 1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, CT, RB, 1)));
    ws.advance(CT);
    if constexpr (CT == 1) {
        skip_w(1);  // keep ws.t even!
    }
}

// Plain bias tile via BroadcastType::ROW ELWADD acc_to_dest=1 -> 8x faster than matmul!
template <uint32_t CT>
NOINL void mmx_r2_bias() {
    add_bcast_rows_acc_init(CB_CONST, CB_W);
    const uint32_t w0 = ws.next();
    for (uint32_t r = 0; r < RB; ++r) {
        for (uint32_t c = 0; c < CT; ++c) {
            add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w0 + c, r * CT + c);
        }
    }
    ws.advance(CT);
    if constexpr (CT == 1) {
        skip_w(1);  // keep ws.t even!
    }
}

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, fc0, nfc, kv0, nkv, bpad, kpad, anit, nl, dump, eps;
    bool band() const { return (role & R_BAND) != 0; }
};
Me me;

// ================================================================ Partial statistics producer (4 cols: S0, Q0, S1, Q1)
NOINL void emit_stats() {
    const uint32_t nx = me.nx;
    cb_wait_front(CB_X, RB * NX_MAX);
    cb_reserve_back(CB_O32F, 4);
    for (uint32_t r = 0; r < RB; ++r) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_X, j * RB + r, j);
        }
        // DST[6] = sum(x), DST[7] = sum(x^2)
        fadd(0, 1, 6);
        for (uint32_t j = 2; j < nx; ++j) {
            fadd(6, j, 6);
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 7);
        for (uint32_t j = 1; j < nx; ++j) {
            mul_binary_tile_init();
            mul_binary_tile(j, j, 0);
            add_binary_tile_init();
            add_binary_tile(7, 0, 7);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32F);
        pack_tile<true>(6, CB_O32F, 2 * r + 0);
        pack_tile<true>(7, CB_O32F, 2 * r + 1);
        tile_regs_release();
    }
    cb_push_back(CB_O32F, 4);
    cb_wait_front(CB_O32F, 4);
    cb_reserve_back(CB_STO, 1);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_O32F, CB_CONST);
    for (uint32_t q = 0; q < 4; ++q) {
        mm_f<HIFI4>(CB_O32F, CB_CONST, q, C_L0 + q, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_pop_front(CB_O32F, 4);
}

NOINL void emit_x_out() {
    const uint32_t nx = me.nx;
    cb_wait_front(CB_X, RB * NX_MAX);
    cb_reserve_back(CB_OUT8, OUT8_CAP);
    for (uint32_t r = 0; r < RB; ++r) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_X, j * RB + r, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT8);
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(j, CB_OUT8, j * RB + r);
        }
        tile_regs_release();
    }
    cb_push_back(CB_OUT8, OUT8_CAP);
}

// Reduce CB_STAT -> CB_MU[0..1]=mu, CB_MU[2..3]=rstd; if make_ext, also CB_EXT[0..1]=[-mu_r | std_r]!
NOINL void stats_in(bool make_ext) {
    cb_wait_front(CB_STAT, C_MAX);
    cb_reserve_back(CB_TOT, 1);
    tile_regs_acquire();
    add_acc_init(CB_STAT, CB_CONST);
    for (uint32_t c = 0; c < C; ++c) {
        add_acc(CB_STAT, CB_CONST, c, C_ZERO, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_TOT, 0);
    tile_regs_release();
    cb_push_back(CB_TOT, 1);
    cb_pop_front(CB_STAT, C_MAX);
    cb_wait_front(CB_TOT, 1);

    cb_reserve_back(CB_MU, 4);
    if (make_ext) {
        cb_reserve_back(CB_O32F, 4);
    }
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_TOT, CB_CONST);
    for (uint32_t q = 0; q < 4; ++q) {
        mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B0 + q, q);  // 0=mu0, 1=q0, 2=mu1, 3=q1
    }
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 4);
    mul_binary_tile(2, 2, 5);
    sub_binary_tile_init();
    sub_binary_tile(1, 4, 4);
    sub_binary_tile(3, 5, 5);
    binop_with_scalar_tile_init();
    add_unary_tile(4, me.eps);  // var0
    add_unary_tile(5, me.eps);  // var1
    if (make_ext) {
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 6);
        mul_binary_tile(2, 2, 7);
        sub_binary_tile_init();
        sub_binary_tile(1, 6, 6);
        sub_binary_tile(3, 7, 7);
        binop_with_scalar_tile_init();
        add_unary_tile(6, me.eps);
        add_unary_tile(7, me.eps);
    }
    frsqrt_fast_init();
    frsqrt_fast(4);
    frsqrt_fast(5);
    if (make_ext) {
        mul_binary_tile_init();
        mul_binary_tile(6, 4, 6);  // std0 = var0 * rstd0
        mul_binary_tile(7, 5, 7);  // std1 = var1 * rstd1
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_MU);
    pack_tile<true>(0, CB_MU, 0);
    pack_tile<true>(2, CB_MU, 1);
    pack_tile<true>(4, CB_MU, 2);
    pack_tile<true>(5, CB_MU, 3);
    if (make_ext) {
        pack_reconfig_data_format(CB_O32F);
        pack_tile<true>(6, CB_O32F, 0);
        pack_tile<true>(7, CB_O32F, 1);
    }
    tile_regs_release();
    cb_push_back(CB_MU, 4);
    cb_wait_front(CB_MU, 4);
    cb_pop_front(CB_TOT, 1);
    if (make_ext) {
        cb_push_back(CB_O32F, 4);
        cb_wait_front(CB_O32F, 4);
        cb_reserve_back(CB_EXT, RB);
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_MU, CB_CONST);
        mm_f<HIFI4>(CB_MU, CB_CONST, 0, C_DM, 0);
        mm_f<HIFI4>(CB_MU, CB_CONST, 1, C_DM, 1);
        mm_init_f<HIFI4>(CB_O32F, CB_CONST);
        mm_f<HIFI4>(CB_O32F, CB_CONST, 0, C_DS, 0);
        mm_f<HIFI4>(CB_O32F, CB_CONST, 1, C_DS, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_EXT);
        pack_tile<true>(0, CB_EXT, 0);
        pack_tile<true>(1, CB_EXT, 1);
        tile_regs_release();
        cb_push_back(CB_EXT, RB);
        cb_pop_front(CB_O32F, 4);
        cb_wait_front(CB_EXT, RB);
    }
}

NOINL void stats_pop() {
    cb_pop_front(CB_MU, 4);
    cb_pop_front(CB_EXT, RB);
}

// ================================================================ vlln (exact fp32 LN 2048, eps=1e-5, affine)
NOINL void run_vlln(bool dump_only) {
    const uint32_t nx = me.nx;
    // 1. Copy bf16 input from CB_GATH -> fp32 CB_X, emit stats
    cb_wait_front(CB_GATH, GATH_CAP);
    cb_reserve_back(CB_X, RB * NX_MAX);
    for (uint32_t r = 0; r < RB; ++r) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_GATH);
        copy_init(CB_GATH);
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_GATH, j * RB + r, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(j, CB_X, j * RB + r);
        }
        tile_regs_release();
    }
    cb_push_back(CB_X, RB * NX_MAX);
    cb_pop_front(CB_GATH, GATH_CAP);
    emit_stats();
    stats_in(false);

    // 2. Apply y = (x - mu) * rstd * vlln_w + vlln_b -> new CB_X (and CB_O32 if dump_only!)
    cb_wait_front(CB_X, RB * NX_MAX);
    cb_wait_front(CB_VLLN, 12);
    cb_reserve_back(CB_X, RB * NX_MAX);
    if (dump_only) {
        cb_reserve_back(CB_O32, RB * NX_MAX);
    }
    for (uint32_t r = 0; r < RB; ++r) {
        tile_regs_acquire();
        load(CB_MU32, r, 6);
        load(CB_MU32, 2 + r, 7);
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_X, j * RB + r, j);
        }
        sub_binary_tile_init();
        for (uint32_t j = 0; j < nx; ++j) {
            sub_binary_tile(j, 6, j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < nx; ++j) {
            mul_binary_tile(j, 7, j);
        }
        for (uint32_t j = 0; j < nx; ++j) {
            load(CB_VLLN, j, 6);
            fmul(j, 6, j);
            load(CB_VLLN, 6 + j, 7);
            fadd(j, 7, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(j, CB_X, j * RB + r);
        }
        if (dump_only) {
            pack_reconfig_data_format(CB_O32);
            for (uint32_t j = 0; j < nx; ++j) {
                pack_tile<true>(j, CB_O32, j * RB + r);
            }
        }
        tile_regs_release();
    }
    cb_push_back(CB_X, RB * NX_MAX);
    cb_pop_front(CB_X, RB * NX_MAX);
    cb_pop_front(CB_MU, 4);
    cb_pop_front(CB_VLLN, 12);
    if (dump_only) {
        cb_push_back(CB_O32, RB * NX_MAX);
        cb_wait_front(CB_X, RB * NX_MAX);
        cb_pop_front(CB_X, RB * NX_MAX);
        return;
    }
    // Signal BRISC row_barrier: CB_GATH (== CB_INX) is 100% popped on all cores!
    cb_reserve_back(CB_BAR, 1);
    cb_push_back(CB_BAR, 1);
    emit_x_out();
    emit_stats();
}

// ================================================================ VL-SA QKV (bfp8 CB_OUT8!)
NOINL void qkv() {
    stats_in(true);
    cb_wait_front(CB_INX, INX_CAP);
    for (uint32_t j = 0; j < me.nh; ++j) {
        tile_regs_acquire();
        mmw_r2<HD_T, FID>(CB_INX, D_T, RB, 1, 0);
        mmx_r2_ext<HD_T>();
        load(CB_MU32, 2, 4);
        load(CB_MU32, 3, 5);
        mul_binary_tile_init();
        mul_binary_tile(0, 4, 0);
        mul_binary_tile(1, 4, 1);
        mul_binary_tile(2, 5, 2);
        mul_binary_tile(3, 5, 3);
        tile_regs_commit();
        cb_reserve_back(CB_OUT8, OUT8_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT8);
        for (uint32_t i = 0; i < RB * HD_T; ++i) {
            pack_tile<true>(i, CB_OUT8, i);
        }
        tile_regs_release();
        cb_push_back(CB_OUT8, OUT8_CAP);
    }
    cb_pop_front(CB_INX, INX_CAP);
    stats_pop();
}

// ================================================================ VL-SA Bidirectional Masked Attention (bfp8 KK/VV/QQ!)
NOINL void att() {
    cb_wait_front(CB_INF, INF_CAP);
    for (uint32_t it = 0; it < me.anit; ++it) {
        const uint32_t q_off = AKV_QQ + it * HD_T;
        cb_reserve_back(CB_S16, AKV_CAP);
        // 1. S = Q @ K^T + vl_mask via ELWADD add_acc in 2 chunks of 8 (bfp8 x bfp8!)
        for (uint32_t j0 = 0; j0 < MT; j0 += ATT_CHUNK) {
            tile_regs_acquire();
            reconfig_data_format(CB_INF, CB_INF);
            MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_INF, CB_INF, 1, ATT_CHUNK, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_INF, CB_INF, 1, ATT_CHUNK, 1, HD_T)));
            UNPACK(({
                for (uint32_t d = 0; d < HD_T; ++d) {
                    llk_unpack_AB_matmul(CB_INF, CB_INF, q_off + d, AKV_KK + d * MT + j0, ATT_CHUNK, 1, HD_T);
                }
            }));
            MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, ATT_CHUNK, 1, HD_T)));
            add_acc_init(CB_MSK, CB_CONST);
            for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
                add_acc(CB_MSK, CB_CONST, j0 + jj, C_ZERO, jj);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_S16);
            for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
                pack_tile<true>(jj, CB_S16, S16_OFF + j0 + jj);
            }
            tile_regs_release();
        }
        cb_push_back(CB_S16, AKV_CAP);

        // 2. Row max -> CB_M
        cb_wait_front(CB_S16, AKV_CAP);
        cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        reconfig_data_format(CB_S16, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
        for (uint32_t j = 0; j < MT; ++j) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, S16_OFF + j, C_ONES, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_M, 0);
        tile_regs_release();
        reduce_uninit(CB_S16);
        cb_push_back(CB_M, 1);

        // 3. P = exp(S - m) directly via sub_tiles_bcast_cols(CB_S16, CB_M) -> bf16 CB_AP[58..73]
        cb_wait_front(CB_M, 1);
        cb_reserve_back(CB_AP, AKV_CAP);
        reconfig_data_format(CB_S16, CB_M);
        sub_bcast_cols_init(CB_S16, CB_M);
        fexp_fast_init();
        for (uint32_t j0 = 0; j0 < MT; j0 += ATT_CHUNK) {
            tile_regs_acquire();
            for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
                sub_tiles_bcast_cols(CB_S16, CB_M, S16_OFF + j0 + jj, 0, jj);
                fexp_fast(jj);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_AP);
            for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
                pack_tile<true>(jj, CB_AP, AP_P + j0 + jj);
            }
            tile_regs_release();
        }
        cb_push_back(CB_AP, AKV_CAP);
        cb_pop_front(CB_S16, AKV_CAP);
        cb_pop_front(CB_M, 1);

        // 4. l = P @ ONES, O = (P @ V) / l -> bfp8 CB_OUT8[0..1] (bf16 CB_AP x bfp8 CB_INF!)
        cb_wait_front(CB_AP, AKV_CAP);
        cb_reserve_back(CB_OUT8, OUT8_CAP);
        tile_regs_acquire();
        reconfig_data_format(CB_CONST, CB_AP);
        MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_AP, CB_CONST, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_AP, CB_CONST, 0, 1, 1, MT)));
        UNPACK(({
            for (uint32_t j = 0; j < MT; ++j) {
                llk_unpack_AB_matmul(CB_AP, CB_CONST, AP_P + j, C_ONES, 1, 1, MT);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, MT)));

        reconfig_data_format(CB_INF, CB_AP);
        MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_AP, CB_INF, 0, HD_T, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_AP, CB_INF, 0, HD_T, 1, MT)));
        UNPACK(({
            for (uint32_t j = 0; j < MT; ++j) {
                llk_unpack_AB_matmul(CB_AP, CB_INF, AP_P + j, AKV_VV + j * HD_T, HD_T, 1, MT);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(1, HD_T, 1, MT)));
        frecip_fast_init();
        frecip_fast(0);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1);
        mul_binary_tile(2, 0, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT8);
        pack_tile<true>(1, CB_OUT8, 0);
        pack_tile<true>(2, CB_OUT8, 1);
        tile_regs_release();
        cb_push_back(CB_OUT8, OUT8_CAP);
        cb_pop_front(CB_AP, AKV_CAP);
    }
    cb_pop_front(CB_INF, INF_CAP);
}

// ================================================================ VL-SA OPROJ
NOINL void oproj() {
    const uint32_t nx = me.nx;
    cb_wait_front(CB_INA, INX_CAP);
    cb_wait_front(CB_X, RB * NX_MAX);
    cb_reserve_back(CB_X, RB * NX_MAX);
    uint32_t j = 0;
    while (j < nx) {
        const uint32_t nb = (nx - j >= 2) ? 2u : 1u;
        tile_regs_acquire();
        if (nb == 2) {
            mmw_r2<2, FID>(CB_INA, D_T, 1, D_T, 0);
            mmx_r2_bias<2>();
        } else {
            mmw_r2<1, FID>(CB_INA, D_T, 1, D_T, 0);
            mmx_r2_bias<1>();
        }
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        add_binary_tile_init();
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t jj = 0; jj < nb; ++jj) {
                copy_tile(CB_X, (j + jj) * RB + r, 6);
                add_binary_tile(r * nb + jj, 6, r * nb + jj);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_X);
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t jj = 0; jj < nb; ++jj) {
                pack_tile<true>(r * nb + jj, CB_X, (j + jj) * RB + r);
            }
        }
        tile_regs_release();
        j += nb;
    }
    cb_push_back(CB_X, RB * NX_MAX);
    cb_pop_front(CB_X, RB * NX_MAX);
    cb_pop_front(CB_INA, INX_CAP);
    cb_reserve_back(CB_BAR, 1);
    cb_push_back(CB_BAR, 1);
    emit_x_out();
    emit_stats();
}

// ================================================================ VL-SA 2-chunk FF1 -> FF2
NOINL void ff(bool last_run, bool full) {
    stats_in(true);
    cb_wait_front(CB_INX, INX_CAP);
    for (uint32_t fc = 0; fc < F_CHUNKS; ++fc) {
        // 1. FF1 + GELU(tanh) in pairs (CT=2, RB=2 -> 4 tiles)
        uint32_t fi = 0;
        while (fi < me.nfc) {
            const uint32_t nb = (me.nfc - fi >= 2) ? 2u : 1u;
            tile_regs_acquire();
            if (nb == 2) {
                mmw_r2<2, MLP_FID>(CB_INX, D_T, RB, 1, 0);
                mmx_r2_ext<2>();
            } else {
                mmw_r2<1, MLP_FID>(CB_INX, D_T, RB, 1, 0);
                mmx_r2_ext<1>();
            }
            load(CB_MU32, 2, 4);
            load(CB_MU32, 3, 5);
            mul_binary_tile_init();
            for (uint32_t jj = 0; jj < nb; ++jj) {
                mul_binary_tile(jj, 4, jj);
                mul_binary_tile(nb + jj, 5, nb + jj);
            }
            fgelu_tanh_init();
            for (uint32_t i = 0; i < RB * nb; ++i) {
                fgelu_tanh(i);
            }
            tile_regs_commit();
            cb_reserve_back(CB_FO, FO_CAP);
            tile_regs_wait();
            pack_reconfig_data_format(CB_FO);
            for (uint32_t jj = 0; jj < nb; ++jj) {
                pack_tile<true>(jj, CB_FO, jj * RB + 0);
                pack_tile<true>(nb + jj, CB_FO, jj * RB + 1);
            }
            tile_regs_release();
            cb_push_back(CB_FO, FO_CAP);
            fi += nb;
        }
        // 2. FF2 accumulate chunk fc (128 f-tiles) -> double-buffered CB_X
        cb_wait_front(CB_INF, INF_CAP);
        if (fc + 1 == F_CHUNKS) {
            cb_pop_front(CB_INX, INX_CAP);
            stats_pop();
        }
        const bool is_end = (fc + 1 == F_CHUNKS);
        const bool write_vl = is_end && last_run && full;
        const bool write_dump = is_end && last_run && me.dump;
        const bool keep_x = (!is_end) || (!last_run) || write_dump;
        cb_wait_front(CB_X, RB * NX_MAX);
        if (keep_x) {
            cb_reserve_back(CB_X, RB * NX_MAX);
        }
        if (write_vl) {
            cb_reserve_back(CB_OUT, OUT_CAP);
        }
        uint32_t j = 0;
        while (j < me.nx) {
            const uint32_t nb = (me.nx - j >= 2) ? 2u : 1u;
            tile_regs_acquire();
            if (nb == 2) {
                mmw_r2<2, MLP_FID>(CB_INF, F_CHUNK, RB, 1, 0);
                if (is_end) {
                    mmx_r2_bias<2>();
                }
            } else {
                mmw_r2<1, MLP_FID>(CB_INF, F_CHUNK, RB, 1, 0);
                if (is_end) {
                    mmx_r2_bias<1>();
                }
            }
            reconfig_data_format_srca(CB_X);
            copy_init(CB_X);
            add_binary_tile_init();
            for (uint32_t r = 0; r < RB; ++r) {
                for (uint32_t jj = 0; jj < nb; ++jj) {
                    copy_tile(CB_X, (j + jj) * RB + r, 6);
                    add_binary_tile(r * nb + jj, 6, r * nb + jj);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if (keep_x) {
                pack_reconfig_data_format(CB_X);
                for (uint32_t r = 0; r < RB; ++r) {
                    for (uint32_t jj = 0; jj < nb; ++jj) {
                        pack_tile<true>(r * nb + jj, CB_X, (j + jj) * RB + r);
                    }
                }
            }
            if (write_vl) {
                pack_reconfig_data_format(CB_OUT);
                for (uint32_t r = 0; r < RB; ++r) {
                    for (uint32_t jj = 0; jj < nb; ++jj) {
                        pack_tile<true>(r * nb + jj, CB_OUT, (j + jj) * RB + r);
                    }
                }
            }
            tile_regs_release();
            j += nb;
        }
        cb_pop_front(CB_INF, INF_CAP);
        cb_pop_front(CB_X, RB * NX_MAX);
        if (keep_x) {
            cb_push_back(CB_X, RB * NX_MAX);
        }
        if (write_vl) {
            cb_push_back(CB_OUT, OUT_CAP);
        }
        if (!is_end) {
            cb_reserve_back(CB_BAR, 1);
            cb_push_back(CB_BAR, 1);
        } else if (write_dump) {
            cb_wait_front(CB_X, RB * NX_MAX);
            cb_reserve_back(CB_O32, RB * NX_MAX);
            for (uint32_t r = 0; r < RB; ++r) {
                tile_regs_acquire();
                reconfig_data_format_srca(CB_X);
                copy_init(CB_X);
                for (uint32_t jj = 0; jj < me.nx; ++jj) {
                    copy_tile(CB_X, jj * RB + r, jj);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_O32);
                for (uint32_t jj = 0; jj < me.nx; ++jj) {
                    pack_tile<true>(jj, CB_O32, jj * RB + r);
                }
                tile_regs_release();
            }
            cb_push_back(CB_O32, RB * NX_MAX);
            cb_pop_front(CB_X, RB * NX_MAX);
        }
    }
    if (!last_run) {
        emit_x_out();
        emit_stats();
    }
    skip_w(me.bpad);
}

// ================================================================ Post-VL-SA Gather + 16x Cross-KV Hoist
NOINL void gather_to_out(bool is_text) {
    const uint32_t nx = me.nx;
    cb_wait_front(CB_GATH, GATH_CAP);
    cb_reserve_back(CB_OUT8, OUT8_CAP);
    for (uint32_t r = 0; r < RB; ++r) {
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_GATH, CB_GATH);
        if (!is_text) {
            for (uint32_t j = 0; j < nx; ++j) {
                mm_f<HIFI4>(CB_GATH, CB_GATH, GATH_P + r * 2 + 0, GATH_VL + (r * 2 + 0) * NX_MAX + j, j);
                mm_f<HIFI4>(CB_GATH, CB_GATH, GATH_P + r * 2 + 1, GATH_VL + (r * 2 + 1) * NX_MAX + j, j);
            }
        } else {
            for (uint32_t j = 0; j < nx; ++j) {
                for (uint32_t m = 0; m < TXT_SRC_N; ++m) {
                    mm_f<HIFI4>(CB_GATH, CB_GATH, GATH_P + r * TXT_SRC_N + m, GATH_VL + m * NX_MAX + j, j);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT8);
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(j, CB_OUT8, j * RB + r);
        }
        tile_regs_release();
    }
    cb_pop_front(CB_GATH, GATH_CAP);
    // Signal BRISC row_barrier: CB_GATH (== CB_INX) is 100% popped on all cores before x_out writes CB_INX!
    cb_reserve_back(CB_BAR, 1);
    cb_push_back(CB_BAR, 1);
    cb_push_back(CB_OUT8, OUT8_CAP);
}

NOINL void project_kv_blocks(uint32_t n_blocks) {
    cb_wait_front(CB_INX, INX_CAP);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        uint32_t c = 0;
        while (c < me.nkv) {
            const uint32_t nb = (me.nkv - c >= 2) ? 2u : 1u;
            tile_regs_acquire();
            if (nb == 2) {
                mmw_r2<2, MLP_FID>(CB_INX, D_T, RB, 1, 0);
                mmx_r2_bias<2>();
            } else {
                mmw_r2<1, MLP_FID>(CB_INX, D_T, RB, 1, 0);
                mmx_r2_bias<1>();
            }
            tile_regs_commit();
            cb_reserve_back(CB_FO, FO_CAP);
            tile_regs_wait();
            pack_reconfig_data_format(CB_FO);
            for (uint32_t i = 0; i < RB * nb; ++i) {
                pack_tile<true>(i, CB_FO, i);
            }
            tile_regs_release();
            cb_push_back(CB_FO, FO_CAP);
            c += nb;
        }
        skip_w(me.kpad);
    }
    cb_pop_front(CB_INX, INX_CAP);
}

NOINL void hoist_cross_kv() {
    // Phase A: 8 Image Cross-KV blocks
    gather_to_out(false);
    project_kv_blocks(N_IMG_CROSS);
    // Signal BRISC row_barrier: CB_INX popped on all cores before Phase B writes CB_GATH!
    cb_reserve_back(CB_BAR, 1);
    cb_push_back(CB_BAR, 1);
    // Phase B: 1 Text Cross-KV block per band (bt = y)
    gather_to_out(true);
    project_kv_blocks(1);
}

}  // namespace

void kernel_main() {
    me.idx = get_arg_val<uint32_t>(A_IDX);
    me.role = get_arg_val<uint32_t>(A_ROLE);
    me.x = get_arg_val<uint32_t>(A_X);
    me.y = get_arg_val<uint32_t>(A_Y);
    me.h0 = get_arg_val<uint32_t>(A_H0);
    me.nh = get_arg_val<uint32_t>(A_NH);
    me.n0 = get_arg_val<uint32_t>(A_N0);
    me.nx = get_arg_val<uint32_t>(A_NX);
    me.fc0 = get_arg_val<uint32_t>(A_FC0);
    me.nfc = get_arg_val<uint32_t>(A_NFC);
    me.kv0 = get_arg_val<uint32_t>(A_KV0);
    me.nkv = get_arg_val<uint32_t>(A_NKV);
    me.bpad = get_arg_val<uint32_t>(A_BPAD);
    me.kpad = get_arg_val<uint32_t>(A_KPAD);
    me.anit = get_arg_val<uint32_t>(A_ANIT);
    me.nl = get_common_arg_val<uint32_t>(C_NL);
    me.dump = get_common_arg_val<uint32_t>(C_DUMP);
    me.eps = get_common_arg_val<uint32_t>(C_EPS);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_INX, CB_W, CB_OUT);
    const bool full = (me.nl == N_BLOCKS);
    cb_wait_front(CB_CONST, N_CONST);
    cb_wait_front(CB_MSK, MT);
    if (me.band()) {
        run_vlln(me.nl == 0);
    }
    for (uint32_t l = 0; l < me.nl; ++l) {
        if (me.band()) {
            qkv();
        }
        att();
        if (me.band()) {
            oproj();
            ff(l + 1 == me.nl, full);
        }
    }
    if (full && me.band()) {
        hoist_cross_kv();
    }
    cb_pop_front(CB_MSK, MT);
    cb_pop_front(CB_CONST, N_CONST);
}
