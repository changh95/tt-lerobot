// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 3 (GR00T_DIT) TRISC:
//   - ROW_MOP=true + k_steps streaming matmuls over continuous depth-4 trid CB_W8
//   - Pre-loaded compact BroadcastType::ROW biases & AdaLN (zero per-block DRAM bias/AdaLN reads!)
//   - Query-row-split 64-core Cross/Self Attention (RT=1, pre-transposed [d, key] K, single-pass text/self,
//     2x7 chunked image -> zero transpose_tile, zero online-softmax alpha rescale!)
//   - Column-owned fp32 residual on 48 Owners + K-split=2 FF2 across all 96 Workers!
//   - Exact fp32 Euler integration on H4 with runtime num_steps = 1..16 via 64B CB_CTRL!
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
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "gd_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Fast branchless degree-4 Horner GELU-tanh (T=3.75, 3x faster SFPU!)
inline void gd_gelu_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x3ad1u, 0xbc09u);
    _sfpu_load_config32_(p_sfpu::LREG13, 0xbd02u, 0xd42eu);
    _sfpu_load_config32_(p_sfpu::LREG14, 0x3e54u, 0xb5a0u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gd_calculate_gelu_tanh() {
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
// Fast 2-row interleaved reciprocal (14-bit exact)
inline void gd_recip_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x4000u, 0x0000u);  // 2.0f
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gd_calculate_recip_fast() {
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
inline void gd_rsqrt_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x5f37u, 0x59dfu);
    _sfpu_load_config32_(p_sfpu::LREG13, 0x3fc0u, 0x0000u);
    _sfpu_load_config32_(p_sfpu::LREG14, 0xbf00u, 0x0000u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gd_calculate_rsqrt_fast() {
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
// Fast shifted-Chebyshev degree-8 Horner SiLU/Swish (for ActionEncoder)
inline void gd_silu_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x3e4cu, 0xcccdu);
    _sfpu_load_config32_(p_sfpu::LREG13, 0x3d5au, 0x8e86u);
    _sfpu_load_config32_(p_sfpu::LREG14, 0xbe57u, 0xa986u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gd_calculate_silu() {
    const sfpi::vFloat c_max = 10.0f;
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0];
        sfpi::vFloat t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0);
        t1 = sfpi::setsgn(t1, 0);
        t0 = sfpi::min(t0, c_max);
        t1 = sfpi::min(t1, c_max);
        sfpi::vFloat u0 = t0 * sfpi::vConstFloatPrgm0 + -1.0f;
        sfpi::vFloat u1 = t1 * sfpi::vConstFloatPrgm0 + -1.0f;
        sfpi::vFloat c = -6.945696473e-02f;
        sfpi::vFloat k = 1.124445051e-01f;
        sfpi::vFloat q0 = u0 * c + k;
        sfpi::vFloat q1 = u1 * c + k;
        q0 = q0 * u0 + sfpi::vConstFloatPrgm1;
        q1 = q1 * u1 + sfpi::vConstFloatPrgm1;
        q0 = q0 * u0 + sfpi::vConstFloatPrgm2;
        q1 = q1 * u1 + sfpi::vConstFloatPrgm2;
        c = 1.841673702e-01f;
        q0 = q0 * u0 + c;
        q1 = q1 * u1 + c;
        c = -1.205591559e-01f;
        q0 = q0 * u0 + c;
        q1 = q1 * u1 + c;
        c = 7.763495296e-02f;
        q0 = q0 * u0 + c;
        q1 = q1 * u1 + c;
        c = -3.377594054e-02f;
        q0 = q0 * u0 + c;
        q1 = q1 * u1 + c;
        c = 6.787597202e-03f;
        q0 = q0 * u0 + c;
        q1 = q1 * u1 + c;
        q0 = t0 * q0;
        q1 = t1 * q1;
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - q1;
        sfpi::dst_reg += 2;
    }
}
// Fast 2-row interleaved softmax exp(x) for x <= 0 (deg-3 setexp poly, high-precision DiT!)
inline void gd_exp21_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x3fb8u, 0xaa3bu);
    _sfpu_load_config32_(p_sfpu::LREG13, 0x42feu, 0x0000u);
    _sfpu_load_config32_(p_sfpu::LREG14, 0x3d9fu, 0xccb7u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gd_calculate_exp21() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0] * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat x1 = sfpi::dst_reg[1] * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        x0 = sfpi::max(x0, 0.0f);
        x1 = sfpi::max(x1, 0.0f);
        sfpi::vFloat z0 = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(x0));
        sfpi::vFloat z1 = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(x1));
        sfpi::vInt ep0 = sfpi::exexp(z0, sfpi::ExponentMode::Biased);
        sfpi::vInt ep1 = sfpi::exexp(z1, sfpi::ExponentMode::Biased);
        sfpi::vFloat m0 = sfpi::setexp(z0, 127);
        sfpi::vFloat m1 = sfpi::setexp(z1, 127);
        sfpi::vFloat c = -8.009345271e-03f;
        sfpi::vFloat q0 = m0 * sfpi::vConstFloatPrgm2 + c;
        sfpi::vFloat q1 = m1 * sfpi::vConstFloatPrgm2 + c;
        c = 4.777769446e-01f;
        q0 = q0 * m0 + c;
        q1 = q1 * m1 + c;
        c = 4.522200000e-01f;
        q0 = q0 * m0 + c;
        q1 = q1 * m1 + c;
        sfpi::dst_reg[0] = sfpi::setexp(q0, ep0);
        sfpi::dst_reg[1] = sfpi::setexp(q1, ep1);
        sfpi::dst_reg += 2;
    }
}
inline void gd_sfpu_noop_init() {}
}  // namespace ckernel::sfpu
#endif

#define GD_NOINL __attribute__((noinline, noclone))
#define GD_OS __attribute__((noinline, noclone, optimize("Os")))

using namespace gdx;

namespace {

#ifdef GD_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(GD_FID);
#else
constexpr MathFidelity FID = MathFidelity::HiFi2;
#endif
#ifdef GD_MLP_FID
constexpr MathFidelity MLP_FID = static_cast<MathFidelity>(GD_MLP_FID);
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
ALWI void fgelu_tanh_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::gd_gelu_fast_init)); }
ALWI void fgelu_tanh(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gd_calculate_gelu_tanh, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void fsilu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::gd_silu_init)); }
ALWI void fsilu(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gd_calculate_silu, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void fexp_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::gd_exp21_fast_init)); }
ALWI void fexp_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gd_calculate_exp21, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void frsqrt_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::gd_rsqrt_fast_init)); }
ALWI void frsqrt_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gd_calculate_rsqrt_fast, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void frecip_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::gd_recip_fast_init)); }
ALWI void frecip_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gd_calculate_recip_fast, (DST_ACCUM_MODE), a, VectorMode::RC));
}
GD_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
GD_NOINL void load_row_vec(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format(CB_CONST, cb);
    add_bcast_rows_init(CB_CONST, cb);
    add_tiles_bcast_rows(CB_CONST, cb, C_ZERO, idx >> 5, dst, idx & 31u);
}
GD_NOINL void load_row_vec2(uint32_t cb, uint32_t idx, uint32_t d0, uint32_t d1) {
    reconfig_data_format(CB_CONST, cb);
    add_bcast_rows_init(CB_CONST, cb);
    const uint32_t t = idx >> 5, r = idx & 31u;
    add_tiles_bcast_rows(CB_CONST, cb, C_ZERO, t, d0, r);
    add_tiles_bcast_rows(CB_CONST, cb, C_ZERO, t, d1, r);
}
GD_NOINL void load_row_vec4(uint32_t cb, uint32_t idx0, uint32_t idx1) {
    reconfig_data_format(CB_CONST, cb);
    add_bcast_rows_init(CB_CONST, cb);
    const uint32_t t0 = idx0 >> 5, r0 = idx0 & 31u;
    const uint32_t t1 = idx1 >> 5, r1 = idx1 & 31u;
    add_tiles_bcast_rows(CB_CONST, cb, C_ZERO, t0, 0, r0);
    add_tiles_bcast_rows(CB_CONST, cb, C_ZERO, t1, 1, r1);
    add_tiles_bcast_rows(CB_CONST, cb, C_ZERO, t0, 2, r0);
    add_tiles_bcast_rows(CB_CONST, cb, C_ZERO, t1, 3, r1);
}
GD_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
GD_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
GD_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
GD_NOINL void faddc(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    add_unary_tile(a, bits);
}
GD_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
GD_NOINL void frsqrt(uint32_t a) {
    rsqrt_tile_init();
    rsqrt_tile(a);
}
GD_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
GD_NOINL void frelu(uint32_t a) {
    relu_tile_init();
    relu_tile(a);
}
GD_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Page-by-page ROW_MOP=true + k_steps matmul over CB_W8 (K * CT is ALWAYS a multiple of PAGE_TILES=8!)
template <uint32_t CT, MathFidelity F = FID>
GD_NOINL void mmw8_r2(uint32_t in0, uint32_t K, uint32_t s, uint32_t kt) {
    constexpr uint32_t K_PER_PAGE = PAGE_TILES / CT;
    const uint32_t n_pages = K / K_PER_PAGE;
    reconfig_data_format(CB_W8, in0);
    MATH((llk_math_matmul_init<F, MM_THROTTLE, true>(in0, CB_W8, 0, CT, RT)));
    UNPACK((llk_unpack_AB_matmul_init(in0, CB_W8, 0, CT, RT, kt)));
    for (uint32_t p = 0; p < n_pages; ++p) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t kk = 0; kk < K_PER_PAGE; ++kk) {
                llk_unpack_AB_matmul(in0, CB_W8, (p * K_PER_PAGE + kk) * s, kk * CT, CT, RT, kt);
            }
        }));
        MATH((llk_math_matmul<F, MM_THROTTLE, true>(0, CT, RT, K_PER_PAGE)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
}

// ================================================================ H0: Exact FP32 LayerNorm Stats Hub (4x faster ELWADD!)
GD_OS void run_h0(uint32_t num_steps, uint32_t eps_blk, uint32_t eps_out) {
    auto do_ln = [&](uint32_t eps_bits) {
        cb_wait_front(CB_STAT, A32_CAP);
        cb_reserve_back(CB_O32F, 4);
        tile_regs_acquire();
        add_acc_init(CB_STAT, CB_CONST);
        for (uint32_t c = 0; c < D_T; ++c) {
            add_acc(CB_STAT, CB_CONST, c, C_ZERO, 0);
        }
        tile_regs_commit();
        cb_pop_front(CB_STAT, A32_CAP);  // pop BEFORE pushing CB_MU -> CB_STAT free & aligned at base 0!
        tile_regs_wait();
        pack_to(0, CB_O32F, 0);
        tile_regs_release();
        cb_push_back(CB_O32F, 4);

        cb_wait_front(CB_O32F, 4);
        cb_reserve_back(CB_MU, 4);
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_O32F, CB_CONST);
        for (uint32_t q = 0; q < 4; ++q) {
            mm_f<HIFI4>(CB_O32F, CB_CONST, 0, C_B0 + q, q);  // 0=mu0, 1=q0, 2=mu1, 3=q1
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 4);
        mul_binary_tile(2, 2, 5);
        sub_binary_tile_init();
        sub_binary_tile(1, 4, 4);
        sub_binary_tile(3, 5, 5);
        binop_with_scalar_tile_init();
        add_unary_tile(4, eps_bits);
        add_unary_tile(5, eps_bits);
        frsqrt_fast_init();
        frsqrt_fast(4);
        frsqrt_fast(5);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_MU);
        pack_tile<true>(0, CB_MU, 0);
        pack_tile<true>(2, CB_MU, 1);
        pack_tile<true>(4, CB_MU, 2);
        pack_tile<true>(5, CB_MU, 3);
        tile_regs_release();
        cb_push_back(CB_MU, 4);
        cb_pop_front(CB_O32F, 4);
    };

    for (uint32_t s = 0; s < num_steps; ++s) {
        for (uint32_t m = 0; m < 2 * N_BLOCKS; ++m) {
            do_ln(eps_blk);
        }
        do_ln(eps_out);
    }
}

// ================================================================ H4: ActionDecoder L2 + FP32 Euler Hub
GD_OS void run_h4(uint32_t num_steps, uint32_t dt_bits) {
    WAYPOINT("GT40");
    cb_wait_front(CB_WDEC2, OUT_T * ACT_T);
    cb_wait_front(CB_RES, 8);           // [0..4] = b_dec2[0..4]
    cb_wait_front(CB_ADA, RT * ACT_T);  // [0..9] = outmask (bf16 0/1)
    cb_wait_front(CB_A32, A32_CAP);     // [35..44] = initial fp32 noise

    // Seed sole-producer fp32 CB_XT32 & initial bf16 CB_XT for step 0's ActionEncoder
    cb_reserve_back(CB_XT32, XT32_SLOT);
    cb_reserve_back(CB_XT, RT * ACT_T);
    for (uint32_t r = 0; r < RT; ++r) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_A32);
        copy_init(CB_A32);
        for (uint32_t c = 0; c < ACT_T; ++c) {
            copy_tile(CB_A32, A32_S + r * ACT_T + c, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_XT32);
        for (uint32_t c = 0; c < ACT_T; ++c) {
            pack_tile<true>(c, CB_XT32, r * ACT_T + c);
        }
        pack_reconfig_data_format(CB_XT);
        for (uint32_t c = 0; c < ACT_T; ++c) {
            pack_tile<true>(c, CB_XT, r * ACT_T + c);
        }
        tile_regs_release();
    }
    cb_pop_front(CB_A32, A32_CAP);
    cb_push_back(CB_XT32, XT32_SLOT);
    cb_push_back(CB_XT, RT * ACT_T);
    WAYPOINT("GT41");

    for (uint32_t s = 0; s < num_steps; ++s) {
        const bool is_last = (s + 1 == num_steps);
        cb_wait_front(CB_CTX, CTX_CAP);
        cb_wait_front(CB_XT32, XT32_SLOT);
        cb_reserve_back(CB_XT32, XT32_SLOT);
        const uint32_t out_cb = is_last ? CB_OUT32 : CB_XT;
        cb_reserve_back(out_cb, RT * ACT_T);
        for (uint32_t c = 0; c < ACT_T; ++c) {
            tile_regs_acquire();
            load(CB_RES, c, 0);
            load(CB_RES, c, 1);
            reconfig_data_format(CB_WDEC2, CB_CTX);
            MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_CTX, CB_WDEC2, 0, 1, RT)));
            UNPACK((llk_unpack_AB_matmul_init(CB_CTX, CB_WDEC2, 0, 1, RT, 1)));
            UNPACK(({
                for (uint32_t k = 0; k < OUT_T; ++k) {
                    llk_unpack_AB_matmul(CB_CTX, CB_WDEC2, k * RT, c * OUT_T + k, 1, RT, 1);
                }
            }));
            MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, 1, RT, OUT_T)));
            fscale(0, dt_bits);
            fscale(1, dt_bits);
            load(CB_XT32, 0 * ACT_T + c, 2);
            load(CB_XT32, 1 * ACT_T + c, 3);
            fadd(0, 2, 0);
            fadd(1, 3, 1);
            load(CB_ADA, 0 * ACT_T + c, 4);
            load(CB_ADA, 1 * ACT_T + c, 5);
            fmul(0, 4, 0);
            fmul(1, 5, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_XT32);
            pack_tile<true>(0, CB_XT32, 0 * ACT_T + c);
            pack_tile<true>(1, CB_XT32, 1 * ACT_T + c);
            pack_reconfig_data_format(out_cb);
            pack_tile<true>(0, out_cb, 0 * ACT_T + c);
            pack_tile<true>(1, out_cb, 1 * ACT_T + c);
            tile_regs_release();
        }
        cb_pop_front(CB_CTX, CTX_CAP);
        cb_pop_front(CB_XT32, XT32_SLOT);
        cb_push_back(CB_XT32, XT32_SLOT);
        cb_push_back(out_cb, RT * ACT_T);
    }

    cb_wait_front(CB_XT32, XT32_SLOT);
    cb_pop_front(CB_XT32, XT32_SLOT);
    cb_pop_front(CB_ADA, RT * ACT_T);
    cb_pop_front(CB_RES, 8);
    cb_pop_front(CB_WDEC2, OUT_T * ACT_T);
}

// ================================================================ Owner helpers
GD_NOINL void owner_emit_stats() {
    cb_wait_front(CB_X, RT);
    cb_reserve_back(CB_O32F, 4);
    tile_regs_acquire();
    load(CB_X, 0, 0);
    load(CB_X, 1, 1);
    fmul(0, 0, 2);
    fmul(1, 1, 3);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_O32F);
    pack_tile<true>(0, CB_O32F, 0);
    pack_tile<true>(2, CB_O32F, 1);
    pack_tile<true>(1, CB_O32F, 2);
    pack_tile<true>(3, CB_O32F, 3);
    tile_regs_release();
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

GD_NOINL void owner_apply_ln(bool use_ada, uint32_t ada_idx, bool pop_x) {
    owner_emit_stats();
    cb_wait_front(CB_MU, 4);
    cb_reserve_back(CB_FO, FO_CAP);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_X);
    copy_init(CB_X);
    copy_tile(CB_X, 0, 0);
    copy_tile(CB_X, 1, 1);
    reconfig_data_format_srca(CB_MU);
    copy_init(CB_MU);
    copy_tile(CB_MU, 0, 2);  // mu0
    copy_tile(CB_MU, 1, 3);  // mu1
    copy_tile(CB_MU, 2, 4);  // rstd0
    copy_tile(CB_MU, 3, 5);  // rstd1
    sub_binary_tile_init();
    sub_binary_tile(0, 2, 0);
    sub_binary_tile(1, 3, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 4, 0);
    mul_binary_tile(1, 5, 1);
    if (use_ada) {
        reconfig_data_format(CB_CONST, CB_ADA);
        add_bcast_rows_init(CB_CONST, CB_ADA);
        add_tiles_bcast_rows(CB_CONST, CB_ADA, C_ZERO, (ada_idx + 0) >> 5, 6, (ada_idx + 0) & 31u);  // 1 + scale
        add_tiles_bcast_rows(CB_CONST, CB_ADA, C_ZERO, (ada_idx + 1) >> 5, 7, (ada_idx + 1) & 31u);  // shift
        mul_binary_tile_init();
        mul_binary_tile(0, 6, 0);
        mul_binary_tile(1, 6, 1);
        add_binary_tile_init();
        add_binary_tile(0, 7, 0);
        add_binary_tile(1, 7, 1);
    }
    tile_regs_commit();
    cb_pop_front(CB_MU, 4);
    if (pop_x) {
        cb_pop_front(CB_X, RT);
    }
    tile_regs_wait();
    pack_reconfig_data_format(CB_FO);
    pack_tile<true>(0, CB_FO, 0);
    pack_tile<true>(1, CB_FO, 1);
    tile_regs_release();
    cb_push_back(CB_FO, FO_CAP);
}

// ================================================================ Unified Cross/Self Attention Core (RT=1, bfp8 KV!)
GD_NOINL void core_attn(uint32_t key_tiles, bool use_mask, uint32_t msk_off) {
    cb_wait_front(CB_AQ, 2);
    cb_wait_front(CB_WORK, WORK_CAP);
    cb_reserve_back(CB_S16, CTX_CAP);

    const uint32_t chunk = (key_tiles > ATT_CHUNK) ? ATT_CHUNK : key_tiles;
    for (uint32_t j0 = 0; j0 < key_tiles; j0 += chunk) {
        tile_regs_acquire();
        reconfig_data_format(CB_WORK, CB_AQ);
        MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_AQ, CB_WORK, 1, chunk, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_AQ, CB_WORK, 1, chunk, 1, HD_T)));
        UNPACK(({
            for (uint32_t d = 0; d < HD_T; ++d) {
                llk_unpack_AB_matmul(CB_AQ, CB_WORK, d, AKV_KK + d * key_tiles + j0, chunk, 1, HD_T);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, chunk, 1, HD_T)));
        if (use_mask) {
            add_acc_init(CB_MSK, CB_CONST);
            for (uint32_t jj = 0; jj < chunk; ++jj) {
                add_acc(CB_MSK, CB_CONST, msk_off + j0 + jj, C_ZERO, jj);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_S16);
        for (uint32_t jj = 0; jj < chunk; ++jj) {
            pack_tile<true>(jj, CB_S16, S16_OFF + j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_S16, CTX_CAP);
    cb_pop_front(CB_AQ, 2);

    // Row max -> CB_M
    cb_wait_front(CB_S16, CTX_CAP);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_S16, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
    for (uint32_t j = 0; j < key_tiles; ++j) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, S16_OFF + j, C_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_S16);
    cb_push_back(CB_M, 1);

    // P = exp(S - m) directly via sub_tiles_bcast_cols(CB_S16, CB_M) -> bf16 CB_AP[72..72+key_tiles-1]
    cb_wait_front(CB_M, 1);
    cb_reserve_back(CB_AP, CTX_CAP);
    reconfig_data_format(CB_S16, CB_M);
    sub_bcast_cols_init(CB_S16, CB_M);
    fexp_fast_init();
    for (uint32_t j0 = 0; j0 < key_tiles; j0 += chunk) {
        tile_regs_acquire();
        for (uint32_t jj = 0; jj < chunk; ++jj) {
            sub_tiles_bcast_cols(CB_S16, CB_M, S16_OFF + j0 + jj, 0, jj);
            fexp_fast(jj);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_AP);
        for (uint32_t jj = 0; jj < chunk; ++jj) {
            pack_tile<true>(jj, CB_AP, AP_P + j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_AP, CTX_CAP);
    cb_pop_front(CB_S16, CTX_CAP);
    cb_pop_front(CB_M, 1);

    // l = P @ ONES, O = (P @ V) / l -> bfp8 CB_FO[0..1] (1.88x faster H1 ctx mcast!)
    cb_wait_front(CB_AP, CTX_CAP);
    cb_reserve_back(CB_FO, FO_CAP);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_AP);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_AP, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_AP, CB_CONST, 0, 1, 1, key_tiles)));
    UNPACK(({
        for (uint32_t j = 0; j < key_tiles; ++j) {
            llk_unpack_AB_matmul(CB_AP, CB_CONST, AP_P + j, C_ONES, 1, 1, key_tiles);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, key_tiles)));

    reconfig_data_format(CB_WORK, CB_AP);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_AP, CB_WORK, 0, HD_T, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_AP, CB_WORK, 0, HD_T, 1, key_tiles)));
    UNPACK(({
        for (uint32_t j = 0; j < key_tiles; ++j) {
            llk_unpack_AB_matmul(CB_AP, CB_WORK, AP_P + j, AKV_VV + j * HD_T, HD_T, 1, key_tiles);
        }
    }));
    MATH((llk_math_matmul<FID, MM_THROTTLE, true>(1, HD_T, 1, key_tiles)));
    frecip_fast_init();
    frecip_fast(0);
    mul_binary_tile_init();
    mul_binary_tile(1, 0, 1);
    mul_binary_tile(2, 0, 2);
    tile_regs_commit();
    cb_pop_front(CB_AP, CTX_CAP);
    cb_pop_front(CB_WORK, WORK_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_FO);
    pack_tile<true>(1, CB_FO, 0);
    pack_tile<true>(2, CB_FO, 1);
    tile_regs_release();
    cb_push_back(CB_FO, FO_CAP);
}

// ================================================================ Compute Worker main loop (id 0..95)
GD_OS void run_worker(uint32_t role, uint32_t wid, uint32_t num_steps) {
    const bool is_own = (role & R_OWN) != 0;
    const bool is_dec = (role & R_DEC) != 0;
    const bool is_attn = (role & R_ATTN) != 0;
    const bool is_k1 = (role & R_K1) != 0;
    const uint32_t n_ada = (num_steps * ADA_VECS_STEP + 31u) >> 5;

    cb_wait_front(CB_BIAS, BIAS_TILES);
    if (is_attn) {
        cb_wait_front(CB_MSK, 4);
    }
    if (is_own) {
        cb_wait_front(CB_ADA, n_ada);
        cb_wait_front(CB_RES, 8);
        // Boot StateEncoder!
        WAYPOINT("GTW0");
        cb_wait_front(CB_CTX, CTX_CAP);
        if (is_dec) {
            tile_regs_acquire();
            load_row_vec(CB_BIAS, BIAS_SE1, 0);
            mm_init_f<FID>(CB_CTX, CB_CTX);
            for (uint32_t k = 0; k < ACT_T; ++k) {
                mm_f<FID>(CB_CTX, CB_CTX, 64 + k, 69 + k, 0);
            }
            frelu(0);
            tile_regs_commit();
            cb_reserve_back(CB_OUT, OUT_CAP);
            tile_regs_wait();
            pack_to(0, CB_OUT, 0);
            tile_regs_release();
            cb_push_back(CB_OUT, OUT_CAP);
        }
        // Wait for H4 mcast of h_s[0..31] into CB_CTX[0..31] (signaled via CB_AQ token!)
        cb_wait_front(CB_AQ, 2);
        cb_pop_front(CB_AQ, 2);
        cb_reserve_back(CB_SFEAT, 1);
        tile_regs_acquire();
        load_row_vec(CB_BIAS, BIAS_SE2, 0);
        mm_init_f<FID>(CB_CTX, CB_CTX);
        for (uint32_t k = 0; k < OUT_T; ++k) {
            mm_f<FID>(CB_CTX, CB_CTX, k, 32 + k, 0);
        }
        // Mask to row 0 only (C_ROW0)!
        load(CB_CONST, C_ROW0, 1);
        fmul(0, 1, 0);
        tile_regs_commit();
        cb_pop_front(CB_CTX, CTX_CAP);
        tile_regs_wait();
        pack_to(0, CB_SFEAT, 0);
        tile_regs_release();
        cb_push_back(CB_SFEAT, 1);
        cb_wait_front(CB_SFEAT, 1);
    }

    for (uint32_t s = 0; s < num_steps; ++s) {
        uint32_t bi = 0;
        const uint32_t ada_step = s * ADA_VECS_STEP;

        // ---- 1. ActionEncoder (Owners 0..47) -> seeds CB_X[0..1]
        WAYPOINT("GTW1");
        if (is_own) {
            // L1: x_t[2, 5] @ W1[5] + b1 -> bfp8 CB_FO[0..1]
            cb_wait_front(CB_XT, RT * ACT_T);
            tile_regs_acquire();
            load_row_vec2(CB_BIAS, bi, 0, 1);
            ++bi;
            mm_init_f<FID>(CB_XT, CB_RES);
            for (uint32_t r = 0; r < RT; ++r) {
                for (uint32_t k = 0; k < ACT_T; ++k) {
                    mm_f<FID>(CB_XT, CB_RES, r * ACT_T + k, k, r);
                }
            }
            tile_regs_commit();
            cb_pop_front(CB_XT, RT * ACT_T);
            cb_reserve_back(CB_FO, FO_CAP);
            tile_regs_wait();
            pack_reconfig_data_format(CB_FO);
            pack_tile<true>(0, CB_FO, 0);
            pack_tile<true>(1, CB_FO, 1);
            tile_regs_release();
            cb_push_back(CB_FO, FO_CAP);

            // L2: swish(a[2, 48] @ W2a[48] + b2_step[s]) -> bfp8 CB_FO[0..1]
            WAYPOINT("GTW2");
            cb_wait_front(CB_IN0, IN0_CAP);
            tile_regs_acquire();
            load_row_vec2(CB_ADA, ada_step + 0, 0, 1);
            mmw8_r2<1, FID>(CB_IN0, D_T, RT, 1);
            fsilu_init();
            fsilu(0);
            fsilu(1);
            tile_regs_commit();
            cb_pop_front(CB_IN0, IN0_CAP);
            cb_reserve_back(CB_FO, FO_CAP);
            tile_regs_wait();
            pack_reconfig_data_format(CB_FO);
            pack_tile<true>(0, CB_FO, 0);
            pack_tile<true>(1, CB_FO, 1);
            tile_regs_release();
            cb_push_back(CB_FO, FO_CAP);

            // L3: (h[2, 48] @ W3[48] + b3 + pos_emb) * act_row_mask + state_feat -> CB_X[0..1]
            WAYPOINT("GTW3");
            cb_wait_front(CB_IN0, IN0_CAP);
            tile_regs_acquire();
            load_row_vec2(CB_BIAS, bi, 0, 1);
            ++bi;
            mmw8_r2<1, FID>(CB_IN0, D_T, RT, 1);
            reconfig_data_format_srca(CB_RES);
            copy_init(CB_RES);
            copy_tile(CB_RES, 5, 2);  // pos_emb r=0
            copy_tile(CB_RES, 6, 3);  // pos_emb r=1
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            add_binary_tile(1, 3, 1);
            reconfig_data_format_srca(CB_CONST);
            copy_init(CB_CONST);
            copy_tile(CB_CONST, C_ACT_R0, 4);
            copy_tile(CB_CONST, C_ACT_R1, 5);
            mul_binary_tile_init();
            mul_binary_tile(0, 4, 0);
            mul_binary_tile(1, 5, 1);
            load(CB_SFEAT, 0, 6);
            fadd(0, 6, 0);
            tile_regs_commit();
            cb_pop_front(CB_IN0, IN0_CAP);
            cb_reserve_back(CB_X, RT);
            tile_regs_wait();
            pack_reconfig_data_format(CB_X);
            pack_tile<true>(0, CB_X, 0);
            pack_tile<true>(1, CB_X, 1);
            tile_regs_release();
            cb_push_back(CB_X, RT);
        }

        // ---- 2. 32 AlternateVLDiT blocks
        for (uint32_t l = 0; l < N_BLOCKS; ++l) {
            const bool is_even = (l & 1u) == 0u;
            const bool is_txt = (l & 3u) == 0u;

            // norm1 (AdaLN, scale FIRST!)
            WAYPOINT("GTW4");
            if (is_own) {
                owner_apply_ln(true, ada_step + 1 + 2 * l, false);
            }

            // Q / K / V projection + Attention!
            WAYPOINT("GTW5");
            if (is_even) {
                if (is_attn) {
                    cb_wait_front(CB_IN0, IN0_CAP);
                    tile_regs_acquire();
                    load_row_vec2(CB_BIAS, bi, 0, 1);
                    ++bi;
                    mmw8_r2<1, MLP_FID>(CB_IN0, D_T, RT, 1);
                    tile_regs_commit();
                    cb_pop_front(CB_IN0, IN0_CAP);
                    cb_reserve_back(CB_OUT, OUT_CAP);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_OUT);
                    pack_tile<true>(0, CB_OUT, 0);
                    pack_tile<true>(1, CB_OUT, 1);
                    tile_regs_release();
                    cb_push_back(CB_OUT, OUT_CAP);

                    WAYPOINT("GTW6");
                    core_attn(is_txt ? TXT_M : IMG_M, is_txt, 0);
                }
            } else {
                // Odd block: ALL 96 workers compute 2 col tiles (ct=2, rt=2 -> DST[0,1]=r0, DST[2,3]=r1)!
                cb_wait_front(CB_IN0, IN0_CAP);
                tile_regs_acquire();
                load_row_vec4(CB_BIAS, bi + 0, bi + 1);
                bi += 2;
                mmw8_r2<2, MLP_FID>(CB_IN0, D_T, RT, 1);
                tile_regs_commit();
                cb_pop_front(CB_IN0, IN0_CAP);
                if (wid < 32) {
                    cb_reserve_back(CB_OUT, OUT_CAP);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_OUT);
                    for (uint32_t i = 0; i < 4; ++i) {
                        pack_tile<true>(i, CB_OUT, i);
                    }
                    tile_regs_release();
                    cb_push_back(CB_OUT, OUT_CAP);
                } else {
                    cb_reserve_back(CB_FO, FO_CAP);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_FO);
                    if (wid < 64) {
                        // K: pack bfp8 directly in [d, r] layout ([d0_r0, d0_r1, d1_r0, d1_r1]) for ROW_MOP Q@K^T!
                        pack_tile<true>(0, CB_FO, 0);
                        pack_tile<true>(2, CB_FO, 1);
                        pack_tile<true>(1, CB_FO, 2);
                        pack_tile<true>(3, CB_FO, 3);
                    } else {
                        // V: pack bfp8 in [r, d] layout ([r0_d0, r0_d1, r1_d0, r1_d1])!
                        for (uint32_t i = 0; i < 4; ++i) {
                            pack_tile<true>(i, CB_FO, i);
                        }
                    }
                    tile_regs_release();
                    cb_push_back(CB_FO, FO_CAP);
                }

                if (is_attn) {
                    WAYPOINT("GTW7");
                    core_attn(SELF_M, true, 2);
                }
            }

            // to_out + residual (Owners 0..47, bfp8 CB_WORK!) + norm3 (plain non-affine LN!)
            WAYPOINT("GTW8");
            if (is_own) {
                cb_wait_front(CB_WORK, WORK_CAP);
                cb_wait_front(CB_X, RT);
                tile_regs_acquire();
                load_row_vec2(CB_BIAS, bi, 0, 1);
                ++bi;
                mmw8_r2<1, MLP_FID>(CB_WORK, H_T, 1, H_T);
                reconfig_data_format_srca(CB_X);
                copy_init(CB_X);
                copy_tile(CB_X, 0, 2);
                copy_tile(CB_X, 1, 3);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                add_binary_tile(1, 3, 1);
                tile_regs_commit();
                cb_pop_front(CB_WORK, WORK_CAP);
                cb_pop_front(CB_X, RT);
                cb_reserve_back(CB_X, RT);
                tile_regs_wait();
                pack_reconfig_data_format(CB_X);
                pack_tile<true>(0, CB_X, 0);
                pack_tile<true>(1, CB_X, 1);
                tile_regs_release();
                cb_push_back(CB_X, RT);

                owner_apply_ln(false, 0, false);
            }

            // FF1 (all 96 Workers: ct=2, rt=2 + bias + gelu_tanh -> CB_FO [f0_r0, f0_r1, f1_r0, f1_r1]!)
            WAYPOINT("GTW9");
            cb_wait_front(CB_IN0, IN0_CAP);
            tile_regs_acquire();
            load_row_vec4(CB_BIAS, bi + 0, bi + 1);
            bi += 2;
            mmw8_r2<2, MLP_FID>(CB_IN0, D_T, RT, 1);
            fgelu_tanh_init();
            for (uint32_t i = 0; i < 4; ++i) {
                fgelu_tanh(i);
            }
            tile_regs_commit();
            cb_pop_front(CB_IN0, IN0_CAP);
            cb_reserve_back(CB_FO, FO_CAP);
            tile_regs_wait();
            pack_reconfig_data_format(CB_FO);
            // Pack f-major [f0_r0, f0_r1, f1_r0, f1_r1] so FF2 reads s=RT=2, kt=1!
            pack_tile<true>(0, CB_FO, 0);
            pack_tile<true>(2, CB_FO, 1);
            pack_tile<true>(1, CB_FO, 2);
            pack_tile<true>(3, CB_FO, 3);
            tile_regs_release();
            cb_push_back(CB_FO, FO_CAP);

            // FF2 (K-split=2 across ALL 96 Workers!)
            WAYPOINT("GTWA");
            cb_wait_front(CB_FFH, WORK_CAP);
            if (is_k1) {
                tile_regs_acquire();
                mmw8_r2<1, MLP_FID>(CB_FFH, F_HALF, RT, 1);
                tile_regs_commit();
                cb_pop_front(CB_FFH, WORK_CAP);  // pop BEFORE pushing CB_OUT32 so CB_WORK is 100% free!
                cb_reserve_back(CB_OUT32, RT);
                tile_regs_wait();
                pack_reconfig_data_format(CB_OUT32);
                pack_tile<true>(0, CB_OUT32, 0);
                pack_tile<true>(1, CB_OUT32, 1);
                tile_regs_release();
                cb_push_back(CB_OUT32, RT);
            } else {
                cb_wait_front(CB_X, RT);
                tile_regs_acquire();
                load_row_vec2(CB_BIAS, bi, 0, 1);
                ++bi;
                mmw8_r2<1, MLP_FID>(CB_FFH, F_HALF, RT, 1);
                reconfig_data_format_srca(CB_X);
                copy_init(CB_X);
                copy_tile(CB_X, 0, 2);
                copy_tile(CB_X, 1, 3);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                add_binary_tile(1, 3, 1);
                WAYPOINT("GTWB");
                cb_wait_front(CB_PART, RT);
                reconfig_data_format_srca(CB_PART);
                copy_init(CB_PART);
                copy_tile(CB_PART, 0, 4);
                copy_tile(CB_PART, 1, 5);
                add_binary_tile_init();
                add_binary_tile(0, 4, 0);
                add_binary_tile(1, 5, 1);
                tile_regs_commit();
                cb_pop_front(CB_FFH, WORK_CAP);
                cb_pop_front(CB_X, RT);
                cb_pop_front(CB_PART, RT);
                cb_reserve_back(CB_X, RT);
                tile_regs_wait();
                pack_reconfig_data_format(CB_X);
                pack_tile<true>(0, CB_X, 0);
                pack_tile<true>(1, CB_X, 1);
                tile_regs_release();
                cb_push_back(CB_X, RT);
            }
        }

        // ---- 3. DiTOutputHead + ActionDecoder W1
        WAYPOINT("GTWC");
        if (is_own) {
            // Final norm_out (eps=1e-6, shift FIRST pre-sorted into (1+scale, shift) at ada_step + 65!)
            owner_apply_ln(true, ada_step + 65, true /*pop_x*/);
        }
        if (is_dec) {
            // proj_out_2 (48 -> 32)
            cb_wait_front(CB_IN0, IN0_CAP);
            tile_regs_acquire();
            load_row_vec2(CB_BIAS, bi, 0, 1);
            ++bi;
            mmw8_r2<1, FID>(CB_IN0, D_T, RT, 1);
            tile_regs_commit();
            cb_pop_front(CB_IN0, IN0_CAP);
            cb_reserve_back(CB_OUT, OUT_CAP);
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT);
            pack_tile<true>(0, CB_OUT, 0);
            pack_tile<true>(1, CB_OUT, 1);
            tile_regs_release();
            cb_push_back(CB_OUT, OUT_CAP);

            // ActionDec W1 (32 -> 32 + ReLU)
            cb_wait_front(CB_CTX, CTX_CAP);
            tile_regs_acquire();
            load_row_vec2(CB_BIAS, bi, 0, 1);
            ++bi;
            mmw8_r2<1, FID>(CB_CTX, OUT_T, RT, 1);
            frelu(0);
            frelu(1);
            tile_regs_commit();
            cb_pop_front(CB_CTX, CTX_CAP);
            cb_reserve_back(CB_OUT, OUT_CAP);
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT);
            pack_tile<true>(0, CB_OUT, 0);
            pack_tile<true>(1, CB_OUT, 1);
            tile_regs_release();
            cb_push_back(CB_OUT, OUT_CAP);
        }
    }

    if (is_own) {
        cb_pop_front(CB_SFEAT, 1);
        cb_pop_front(CB_RES, 8);
        cb_pop_front(CB_ADA, n_ada);
    }
    if (is_attn) {
        cb_pop_front(CB_MSK, 4);
    }
    cb_pop_front(CB_BIAS, BIAS_TILES);
}

}  // namespace

void kernel_main() {
    WAYPOINT("GT00");
    const uint32_t role = get_arg_val<uint32_t>(A_ROLE);
    const uint32_t wid = get_arg_val<uint32_t>(A_WID);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_OUT);
    cb_wait_front(CB_CTRL, 1);
    const uint32_t num_steps = read_tile_value(CB_CTRL, 0, 0);
    const uint32_t dt_bits = read_tile_value(CB_CTRL, 0, 1);
    cb_pop_front(CB_CTRL, 1);
    if (!(role & (R_WORK | R_H0 | R_H4))) {
        WAYPOINT("GT99");
        return;
    }
    WAYPOINT("GT01");
    cb_wait_front(CB_CONST, N_CONST);
    if (role & R_H0) {
        run_h0(num_steps, get_common_arg_val<uint32_t>(C_EPS_BLK), get_common_arg_val<uint32_t>(C_EPS_OUT));
    } else if (role & R_H4) {
        run_h4(num_steps, dt_bits);
    } else if (role & R_WORK) {
        run_worker(role, wid, num_steps);
    }
    cb_pop_front(CB_CONST, N_CONST);
    WAYPOINT("GT99");
}
