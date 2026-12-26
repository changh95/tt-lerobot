// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 2A (GR00T_PREFIX) TRISC:
//   - 16L Qwen3-VL-2B LM on 8 bands x RB=2 row tiles (512 tokens), ROW_MOP=true + k_steps matmuls!
//   - Exact fp32 residual, RMSNorm, QK-Norm, interleaved mRoPE, DeepStack adds (layers 0..2), NO final RMSNorm!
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
#include "gp_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Fast branchless constrained degree-5 Horner SiLU (T=8.0, 2x faster SFPU!)
inline void gp_silu_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0xb7b0u, 0x9886u);  // c5 = -2.105186e-05
    _sfpu_load_config32_(p_sfpu::LREG13, 0x3a55u, 0x5ad1u);  // c4 = +8.138838e-04
    _sfpu_load_config32_(p_sfpu::LREG14, 0xbc4au, 0xd064u);  // c3 = -1.237879e-02
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gp_calculate_silu() {
    const sfpi::vFloat c_max = 8.0f;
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
        sfpi::vFloat c = 9.324967405e-02f;
        q0 = q0 * t0 + c;
        q1 = q1 * t1 + c;
        c = -3.512082599e-01f;
        q0 = q0 * t0 + c;
        q1 = q1 * t1 + c;
        c = 5.357846309e-01f;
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
inline void gp_exp21_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x3fb8u, 0xaa3bu);  // log2(e)
    _sfpu_load_config32_(p_sfpu::LREG13, 0x42fdu, 0xe9a3u);  // 127.0 - 0.043677
    _sfpu_load_config32_(p_sfpu::LREG14, 0x4400u, 0x0000u);  // 512.0
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gp_calculate_exp21() {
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
inline void gp_recip_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x4000u, 0x0000u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gp_calculate_recip_fast() {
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
inline void gp_rsqrt_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x5f37u, 0x59dfu);
    _sfpu_load_config32_(p_sfpu::LREG13, 0x3fc0u, 0x0000u);
    _sfpu_load_config32_(p_sfpu::LREG14, 0xbf00u, 0x0000u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gp_calculate_rsqrt_fast() {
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
inline void gp_sfpu_noop_init() {}
}  // namespace ckernel::sfpu
#endif

#define NOINL __attribute__((noinline, noclone))

using namespace gpx;

namespace {

constexpr uint32_t C = get_compile_time_arg_val(CT_C);
#ifdef GP_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(GP_FID);
#else
constexpr MathFidelity FID = MathFidelity::HiFi2;
#endif
#ifdef GP_MLP_FID
constexpr MathFidelity MLP_FID = static_cast<MathFidelity>(GP_MLP_FID);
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

ALWI void fsilu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::gp_silu_init)); }
ALWI void fsilu(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gp_calculate_silu, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void fexp_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::gp_exp21_fast_init)); }
ALWI void fexp_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gp_calculate_exp21, (DST_ACCUM_MODE), a, VectorMode::RC));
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
NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
NOINL void faddc(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    add_unary_tile(a, bits);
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
ALWI void frsqrt_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::gp_rsqrt_fast_init)); }
ALWI void frsqrt_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gp_calculate_rsqrt_fast, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void frecip_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::gp_recip_fast_init)); }
ALWI void frecip_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gp_calculate_recip_fast, (DST_ACCUM_MODE), a, VectorMode::RC));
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

// Page-aligned weight streamer (every op in GR00T_PREFIX is a multiple of PAGE_TILES=8!)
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

// Ultra-fast ROW_MOP=true + k_steps streaming matmul for RB=2 rows x CT cols (DST[r*CT + c])!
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

struct Me {
    uint32_t idx, role, x, y, h0, nh, v0, nv, n0, nx, f0, nf, lpad;
    uint32_t nit, it[MAX_IT], nl, dump, eps, inv_hd;
    bool band() const { return (role & R_BAND) != 0; }
};
Me me;

// ================================================================ Residual stats & gamma-scaled output
// Given resident CB_X (12 fp32 tiles: j*RB + r) and L1-resident compact CB_GAM, compute:
//   - CB_STO[0]: 2-col packed sum-sq (col 0 = r0, col 1 = r1)
//   - CB_OUT8[0..nx*2-1]: bfp8(x * gamma) in k-major [j*RB + r] layout!
NOINL void emit_norm_out(uint32_t g_base) {
    const uint32_t nx = me.nx;
    cb_wait_front(CB_X, RB * NX_MAX);
    cb_reserve_back(CB_SQ, RB);
    cb_reserve_back(CB_OUT8, OUT8_CAP);

    for (uint32_t r = 0; r < RB; ++r) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_X, j * RB + r, j);
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 6);
        for (uint32_t j = 1; j < nx; ++j) {
            mul_binary_tile_init();
            mul_binary_tile(j, j, 7);
            add_binary_tile_init();
            add_binary_tile(6, 7, 6);
        }
        reconfig_data_format(CB_CONST, CB_GAM);
        add_bcast_rows_init(CB_CONST, CB_GAM);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < nx; ++j) {
            const uint32_t gidx = g_base + j;
            add_tiles_bcast_rows(CB_CONST, CB_GAM, C_ZERO, gidx >> 5, 7, gidx & 31u);
            mul_binary_tile(j, 7, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(6, CB_SQ, r);
        pack_reconfig_data_format(CB_OUT8);
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(j, CB_OUT8, j * RB + r);
        }
        tile_regs_release();
    }
    cb_push_back(CB_SQ, RB);
    cb_push_back(CB_OUT8, OUT8_CAP);

    // 2. Pack CB_SQ[0..1] row sums into 1 tile CB_STO[0] (col 0 = r0, col 1 = r1)
    cb_wait_front(CB_SQ, RB);
    cb_reserve_back(CB_STO, 1);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_SQ, CB_CONST);
    mm_f<HIFI4>(CB_SQ, CB_CONST, 0, C_L0, 0);
    mm_f<HIFI4>(CB_SQ, CB_CONST, 1, C_L1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_pop_front(CB_SQ, RB);
}

// ================================================================ Row RMSNorm rstd[0..1]
NOINL void rstd_in() {
    cb_wait_front(CB_STAT, C_MAX);
    cb_reserve_back(CB_SQ, RB);
    tile_regs_acquire();
    add_acc_init(CB_STAT, CB_CONST);
    for (uint32_t c = 0; c < C; ++c) {
        add_acc(CB_STAT, CB_CONST, c, C_ZERO, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_SQ, 0);
    tile_regs_release();
    cb_push_back(CB_SQ, RB);
    cb_pop_front(CB_STAT, C_MAX);

    cb_wait_front(CB_SQ, RB);
    cb_reserve_back(CB_RS, RB);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_SQ, CB_CONST);
    mm_f<HIFI4>(CB_SQ, CB_CONST, 0, C_B0, 0);
    mm_f<HIFI4>(CB_SQ, CB_CONST, 0, C_B1, 1);
    binop_with_scalar_tile_init();
    add_unary_tile(0, me.eps);
    add_unary_tile(1, me.eps);
    frsqrt_fast_init();
    frsqrt_fast(0);
    frsqrt_fast(1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_RS);
    pack_tile<true>(0, CB_RS, 0);
    pack_tile<true>(1, CB_RS, 1);
    tile_regs_release();
    cb_push_back(CB_RS, RB);
    cb_pop_front(CB_SQ, RB);
    cb_wait_front(CB_RS, RB);
}

// ================================================================ init_x0 (text + local 2-tile image splice)
NOINL void init_x0() {
    const uint32_t nx = me.nx;
    cb_wait_front(CB_DP, DP_CAP);
    cb_reserve_back(CB_X, RB * NX_MAX);
    for (uint32_t r = 0; r < RB; ++r) {
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_DP, CB_DP);
        for (uint32_t j = 0; j < nx; ++j) {
            mm_f<HIFI4>(CB_DP, CB_DP, DP_P + r * 2 + 0, DP_IMG + (r * 2 + 0) * NX_MAX + j, j);
            mm_f<HIFI4>(CB_DP, CB_DP, DP_P + r * 2 + 1, DP_IMG + (r * 2 + 1) * NX_MAX + j, j);
        }
        reconfig_data_format_srca(CB_DP);
        copy_init(CB_DP);
        add_binary_tile_init();
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_DP, DP_TEXT + r * NX_MAX + j, 7);
            add_binary_tile(j, 7, j);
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
    cb_pop_front(CB_DP, DP_CAP);
    // Signal BRISC row_barrier: CB_DP (== CB_INX) is 100% popped!
    cb_reserve_back(CB_BAR, 1);
    cb_push_back(CB_BAR, 1);
    emit_norm_out(GAM_G1);
}

// ================================================================ QKV (bfp8 CB_OUT8 + L1-resident CB_GAM!)
NOINL void qkv_head(uint32_t l, uint32_t hh) {
    // 1. Project both row tiles x 4 head tiles in ONE single ROW_MOP call -> CB_ACC[0..7]
    cb_reserve_back(CB_ACC, RB * HD_T);
    tile_regs_acquire();
    mmw_r2<HD_T, FID>(CB_INX, D_T, RB, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_ACC);
    for (uint32_t i = 0; i < RB * HD_T; ++i) {
        pack_tile<true>(i, CB_ACC, i);
    }
    tile_regs_release();
    cb_push_back(CB_ACC, RB * HD_T);
    cb_wait_front(CB_ACC, RB * HD_T);

    // 2. Compute exact per-head sum((rstd[r] * z)^2) -> CB_SQ[0..1]
    cb_reserve_back(CB_SQ, RB);
    for (uint32_t r = 0; r < RB; ++r) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_ACC);
        copy_init(CB_ACC);
        for (uint32_t c = 0; c < HD_T; ++c) {
            copy_tile(CB_ACC, r * HD_T + c, c);
        }
        load(CB_RS, r, 4);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < HD_T; ++c) {
            mul_binary_tile(c, 4, c);
        }
        mul_binary_tile(0, 0, 4);
        mul_binary_tile(1, 1, 5);
        mul_binary_tile(2, 2, 6);
        mul_binary_tile(3, 3, 7);
        add_binary_tile_init();
        add_binary_tile(4, 5, 4);
        add_binary_tile(4, 6, 4);
        add_binary_tile(4, 7, 4);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(4, CB_SQ, r);
        tile_regs_release();
    }
    cb_push_back(CB_SQ, RB);
    cb_wait_front(CB_SQ, RB);

    // 3. Fused (rstd[r] * qk_rstd[r]) * z * qk_gamma + exact fp32 mRoPE -> bfp8 CB_OUT8[r*4 + c]
    const uint32_t g0 = l * GAM_PER_LAYER + ((hh < NQH) ? GAM_GQ : GAM_GK);
    cb_reserve_back(CB_OUT8, OUT8_CAP);
    for (uint32_t r = 0; r < RB; ++r) {
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_SQ, CB_CONST);
        mm_f<HIFI4>(CB_SQ, CB_CONST, r, C_ONES, 0);
        fscale(0, me.inv_hd);
        faddc(0, me.eps);
        frsqrt(0);
        load(CB_RS, r, 5);
        fmul(0, 5, 0);  // fused scale = rstd[r] * qk_rstd[r]!
        reconfig_data_format_srca(CB_ACC);
        copy_init(CB_ACC);
        for (uint32_t c = 0; c < HD_T; ++c) {
            copy_tile(CB_ACC, r * HD_T + c, 1 + c);
        }
        reconfig_data_format(CB_CONST, CB_GAM);
        add_bcast_rows_init(CB_CONST, CB_GAM);
        add_tiles_bcast_rows(CB_CONST, CB_GAM, C_ZERO, (g0 + 0) >> 5, 5, (g0 + 0) & 31u);
        add_tiles_bcast_rows(CB_CONST, CB_GAM, C_ZERO, (g0 + 1) >> 5, 6, (g0 + 1) & 31u);
        add_tiles_bcast_rows(CB_CONST, CB_GAM, C_ZERO, (g0 + 2) >> 5, 7, (g0 + 2) & 31u);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < HD_T; ++c) {
            mul_binary_tile(1 + c, 0, 1 + c);
        }
        mul_binary_tile(1, 5, 1);
        mul_binary_tile(2, 6, 2);
        mul_binary_tile(3, 7, 3);
        add_tiles_bcast_rows(CB_CONST, CB_GAM, C_ZERO, (g0 + 3) >> 5, 5, (g0 + 3) & 31u);
        mul_binary_tile(4, 5, 4);
        const uint32_t tb = r * 8;
        reconfig_data_format_srca(CB_TAB);
        copy_init(CB_TAB);
        for (uint32_t c = 0; c < 2; ++c) {
            const uint32_t a = 1 + c, b = 3 + c;
            copy_tile(CB_TAB, tb + 4 + c, 5);
            copy_tile(CB_TAB, tb + 6 + c, 6);
            copy_tile(CB_TAB, tb + c, 7);
            mul_binary_tile_init();
            mul_binary_tile(b, 5, 5);
            mul_binary_tile(a, 6, 6);
            mul_binary_tile(a, 7, a);
            copy_tile(CB_TAB, tb + 2 + c, 7);
            mul_binary_tile(b, 7, b);
            add_binary_tile_init();
            add_binary_tile(a, 5, a);
            add_binary_tile(b, 6, b);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT8);
        for (uint32_t c = 0; c < HD_T; ++c) {
            pack_tile<true>(1 + c, CB_OUT8, r * HD_T + c);
        }
        tile_regs_release();
    }
    cb_push_back(CB_OUT8, OUT8_CAP);
    cb_pop_front(CB_SQ, RB);
    cb_pop_front(CB_ACC, RB * HD_T);
}

NOINL void qkv_v() {
    // nv in {1, 2, 3, 4} -> stream in chunks of ct in {2, 1} into ONE bfp8 CB_OUT8 push!
    cb_reserve_back(CB_OUT8, OUT8_CAP);
    uint32_t c = 0;
    while (c < me.nv) {
        const uint32_t nb = (me.nv - c >= 2) ? 2u : 1u;
        tile_regs_acquire();
        if (nb == 2) {
            mmw_r2<2, FID>(CB_INX, D_T, RB, 1, 0);
        } else {
            mmw_r2<1, FID>(CB_INX, D_T, RB, 1, 0);
        }
        load(CB_RS, 0, 4);
        load(CB_RS, 1, 5);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < nb; ++i) {
            mul_binary_tile(i, 4, i);
            mul_binary_tile(nb + i, 5, nb + i);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT8);
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile<true>(i, CB_OUT8, c + i);
            pack_tile<true>(nb + i, CB_OUT8, me.nv + c + i);
        }
        tile_regs_release();
        c += nb;
    }
    cb_push_back(CB_OUT8, OUT8_CAP);
}

NOINL void qkv(uint32_t l) {
    rstd_in();
    cb_wait_front(CB_INX, INX_CAP);
    for (uint32_t j = 0; j < me.nh; ++j) {
        qkv_head(l, me.h0 + j);
    }
    if (me.nv > 0) {
        qkv_v();
    }
    cb_pop_front(CB_INX, INX_CAP);
    cb_pop_front(CB_RS, RB);
}

// ================================================================ Causal Attention (bfp8 KK/VV/QQ all in CB_INF!)
NOINL void att_item(uint32_t k_idx, uint32_t it) {
    const uint32_t r = it % MT, KT = r + 1;
    const uint32_t q_off = AKV_QQ + k_idx * HD_T;
    cb_reserve_back(CB_S16, AKV_CAP);

    // 1. S = Q @ K^T + C_CAUSAL on diagonal tile ONLY (j == r), bfp8 x bfp8!
    for (uint32_t j0 = 0; j0 < KT; j0 += ATT_CHUNK) {
        const uint32_t n = (KT - j0 < ATT_CHUNK) ? (KT - j0) : ATT_CHUNK;
        tile_regs_acquire();
        reconfig_data_format(CB_INF, CB_INF);
        MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_INF, CB_INF, 1, n, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_INF, CB_INF, 1, n, 1, HD_T)));
        UNPACK(({
            for (uint32_t d = 0; d < HD_T; ++d) {
                llk_unpack_AB_matmul(CB_INF, CB_INF, q_off + d, AKV_KK + d * MT + j0, n, 1, HD_T);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, n, 1, HD_T)));
        if (r >= j0 && r < j0 + n) {
            add_acc_init(CB_CONST, CB_CONST);
            add_acc(CB_CONST, CB_CONST, C_CAUSAL, C_ZERO, r - j0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_S16);
        for (uint32_t jj = 0; jj < n; ++jj) {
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
    for (uint32_t j = 0; j < KT; ++j) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, S16_OFF + j, C_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_S16);
    cb_push_back(CB_M, 1);

    // 3. P = exp(S - m) directly via sub_tiles_bcast_cols(CB_S16, CB_M) -> bf16 CB_AP[94..109]
    cb_wait_front(CB_M, 1);
    cb_reserve_back(CB_AP, AKV_CAP);
    reconfig_data_format(CB_S16, CB_M);
    sub_bcast_cols_init(CB_S16, CB_M);
    fexp_fast_init();
    for (uint32_t j0 = 0; j0 < KT; j0 += ATT_CHUNK) {
        const uint32_t n = (KT - j0 < ATT_CHUNK) ? (KT - j0) : ATT_CHUNK;
        tile_regs_acquire();
        for (uint32_t jj = 0; jj < n; ++jj) {
            sub_tiles_bcast_cols(CB_S16, CB_M, S16_OFF + j0 + jj, 0, jj);
            fexp_fast(jj);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_AP);
        for (uint32_t jj = 0; jj < n; ++jj) {
            pack_tile<true>(jj, CB_AP, AP_P + j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_AP, AKV_CAP);
    cb_pop_front(CB_S16, AKV_CAP);
    cb_pop_front(CB_M, 1);

    // 4. l = P @ ONES, O = (P @ V) / l -> bfp8 CB_OUT8[0..3] (bf16 CB_AP x bfp8 CB_INF!)
    cb_wait_front(CB_AP, AKV_CAP);
    cb_reserve_back(CB_OUT8, OUT8_CAP);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_AP);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_AP, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_AP, CB_CONST, 0, 1, 1, KT)));
    UNPACK(({
        for (uint32_t j = 0; j < KT; ++j) {
            llk_unpack_AB_matmul(CB_AP, CB_CONST, AP_P + j, C_ONES, 1, 1, KT);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, KT)));

    reconfig_data_format(CB_INF, CB_AP);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_AP, CB_INF, 0, HD_T, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_AP, CB_INF, 0, HD_T, 1, KT)));
    UNPACK(({
        for (uint32_t j = 0; j < KT; ++j) {
            llk_unpack_AB_matmul(CB_AP, CB_INF, AP_P + j, AKV_VV + j * HD_T, HD_T, 1, KT);
        }
    }));
    MATH((llk_math_matmul<FID, MM_THROTTLE, true>(1, HD_T, 1, KT)));
    frecip_fast_init();
    frecip_fast(0);
    mul_binary_tile_init();
    for (uint32_t d = 0; d < HD_T; ++d) {
        mul_binary_tile(1 + d, 0, 1 + d);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT8);
    for (uint32_t d = 0; d < HD_T; ++d) {
        pack_tile<true>(1 + d, CB_OUT8, d);
    }
    tile_regs_release();
    cb_push_back(CB_OUT8, OUT8_CAP);
    cb_pop_front(CB_AP, AKV_CAP);
}

NOINL void att() {
    if (me.nit == 0) {
        return;
    }
    cb_wait_front(CB_INF, INF_CAP);
    for (uint32_t k = 0; k < me.nit; ++k) {
        att_item(k, me.it[k]);
    }
    cb_pop_front(CB_INF, INF_CAP);
}

// ================================================================ OPROJ
NOINL void oproj(uint32_t l) {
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
        } else {
            mmw_r2<1, FID>(CB_INA, D_T, 1, D_T, 0);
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
    // Signal BRISC row_barrier: CB_INA (== CB_INX) is 100% popped!
    cb_reserve_back(CB_BAR, 1);
    cb_push_back(CB_BAR, 1);
    emit_norm_out(l * GAM_PER_LAYER + GAM_G2);
}

// ================================================================ GATE + UP (SwiGLU, ROW_MOP ct=2, rt=2!)
NOINL void gateup() {
    rstd_in();
    cb_wait_front(CB_INX, INX_CAP);
    for (uint32_t blk = 0; blk < GU_BLKS; ++blk) {
        const uint32_t f0 = blk * GU_BLK;
        cb_reserve_back(CB_FO, FO_CAP);
        if (f0 < me.nf) {
            const uint32_t nb = (me.nf - f0 < GU_BLK) ? (me.nf - f0) : GU_BLK;
            for (uint32_t fi = 0; fi < nb; ++fi) {
                tile_regs_acquire();
                // Weight stream has [Wg[k, f], Wu[k, f]] -> DST[0]=g(r0), DST[1]=u(r0), DST[2]=g(r1), DST[3]=u(r1)!
                mmw_r2<2, MLP_FID>(CB_INX, D_T, RB, 1, 0);
                load(CB_RS, 0, 4);
                load(CB_RS, 1, 5);
                mul_binary_tile_init();
                mul_binary_tile(0, 4, 0);
                mul_binary_tile(1, 4, 1);
                mul_binary_tile(2, 5, 2);
                mul_binary_tile(3, 5, 3);
                fsilu_init();
                fsilu(0);
                fsilu(2);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                mul_binary_tile(2, 3, 2);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_FO);
                pack_tile<true>(0, CB_FO, fi * RB + 0);
                pack_tile<true>(2, CB_FO, fi * RB + 1);
                tile_regs_release();
            }
        }
        // Pop CB_INX BEFORE pushing the final CB_FO block so BRISC can immediately load CB_DP (aliased to CB_INX)!
        if (blk + 1 == GU_BLKS) {
            cb_pop_front(CB_INX, INX_CAP);
            cb_pop_front(CB_RS, RB);
        }
        cb_push_back(CB_FO, FO_CAP);
    }
}

// ================================================================ DOWN (+ DeepStack on l < 3, raw output on last layer!)
NOINL void downproj(uint32_t l, bool last_run, bool full) {
    const uint32_t nx = me.nx;
    cb_wait_front(CB_INF, INF_CAP);
    cb_wait_front(CB_X, RB * NX_MAX);
    if (l < N_DEEP) {
        cb_wait_front(CB_DP, DP_CAP);
    }
    const bool write_out = last_run && full;
    const bool write_dump = last_run && me.dump;
    const bool keep_x = (!last_run) || write_dump;
    if (write_out) {
        cb_reserve_back(CB_OUT, OUT_CAP);
    }
    if (keep_x) {
        cb_reserve_back(CB_X, RB * NX_MAX);
    }
    uint32_t j = 0;
    while (j < nx) {
        const uint32_t nb = (nx - j >= 2) ? 2u : 1u;
        tile_regs_acquire();
        if (nb == 2) {
            mmw_r2<2, MLP_FID>(CB_INF, F_T, RB, 1, 0);
        } else {
            mmw_r2<1, MLP_FID>(CB_INF, F_T, RB, 1, 0);
        }
        if (l < N_DEEP) {
            mm_init_f<HIFI4>(CB_DP, CB_DP);
            for (uint32_t r = 0; r < RB; ++r) {
                for (uint32_t jj = 0; jj < nb; ++jj) {
                    mm_f<HIFI4>(CB_DP, CB_DP, DP_P + r * 2 + 0, DP_IMG + (r * 2 + 0) * NX_MAX + j + jj, r * nb + jj);
                    mm_f<HIFI4>(CB_DP, CB_DP, DP_P + r * 2 + 1, DP_IMG + (r * 2 + 1) * NX_MAX + j + jj, r * nb + jj);
                }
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
        if (write_out) {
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
    if (l < N_DEEP) {
        cb_pop_front(CB_DP, DP_CAP);
    }
    if (!last_run) {
        cb_push_back(CB_X, RB * NX_MAX);
        if (l < N_DEEP) {
            // Signal BRISC row_barrier: CB_DP (== CB_INX) is 100% popped!
            cb_reserve_back(CB_BAR, 1);
            cb_push_back(CB_BAR, 1);
        }
        emit_norm_out((l + 1) * GAM_PER_LAYER + GAM_G1);
    } else {
        if (write_out) {
            cb_push_back(CB_OUT, OUT_CAP);
        }
        if (write_dump) {
            // CB_DP is now 100% popped -> safe to copy CB_X -> CB_O32 (aliased to CB_DP) for BRISC xdump!
            cb_push_back(CB_X, RB * NX_MAX);
            cb_wait_front(CB_X, RB * NX_MAX);
            cb_reserve_back(CB_O32, RB * NX_MAX);
            for (uint32_t r = 0; r < RB; ++r) {
                tile_regs_acquire();
                reconfig_data_format_srca(CB_X);
                copy_init(CB_X);
                for (uint32_t jj = 0; jj < nx; ++jj) {
                    copy_tile(CB_X, jj * RB + r, jj);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_O32);
                for (uint32_t jj = 0; jj < nx; ++jj) {
                    pack_tile<true>(jj, CB_O32, jj * RB + r);
                }
                tile_regs_release();
            }
            cb_push_back(CB_O32, RB * NX_MAX);
            cb_pop_front(CB_X, RB * NX_MAX);
        }
    }
    skip_w(me.lpad);
}

}  // namespace

void kernel_main() {
    me.idx = get_arg_val<uint32_t>(A_IDX);
    me.role = get_arg_val<uint32_t>(A_ROLE);
    me.x = get_arg_val<uint32_t>(A_X);
    me.y = get_arg_val<uint32_t>(A_Y);
    me.h0 = get_arg_val<uint32_t>(A_H0);
    me.nh = get_arg_val<uint32_t>(A_NH);
    me.v0 = get_arg_val<uint32_t>(A_V0);
    me.nv = get_arg_val<uint32_t>(A_NV);
    me.n0 = get_arg_val<uint32_t>(A_N0);
    me.nx = get_arg_val<uint32_t>(A_NX);
    me.f0 = get_arg_val<uint32_t>(A_F0);
    me.nf = get_arg_val<uint32_t>(A_NF);
    me.lpad = get_arg_val<uint32_t>(A_LPAD);
    me.nit = get_arg_val<uint32_t>(A_NIT);
    for (uint32_t k = 0; k < MAX_IT; ++k) {
        me.it[k] = get_arg_val<uint32_t>(A_IT0 + k);
    }
    me.nl = get_common_arg_val<uint32_t>(C_NL);
    me.dump = get_common_arg_val<uint32_t>(C_DUMP);
    me.eps = get_common_arg_val<uint32_t>(C_EPS);
    me.inv_hd = get_common_arg_val<uint32_t>(C_INV_HD);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_INX, CB_W, CB_OUT);
    const bool full = (me.nl == N_LAYERS);
    cb_wait_front(CB_CONST, N_CONST);
    if (me.band()) {
        cb_wait_front(CB_GAM, GAM_TILES);
        cb_wait_front(CB_TAB, RB * 8);
        init_x0();
    }
    for (uint32_t l = 0; l < me.nl; ++l) {
        if (me.band()) {
            qkv(l);
        }
        att();
        if (me.band()) {
            oproj(l);
            gateup();
            downproj(l, l + 1 == me.nl, full);
        }
    }
    if (me.band()) {
        cb_pop_front(CB_TAB, RB * 8);
        cb_pop_front(CB_GAM, GAM_TILES);
    }
    cb_pop_front(CB_CONST, N_CONST);
}
