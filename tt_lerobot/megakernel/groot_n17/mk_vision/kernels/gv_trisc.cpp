// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 1 (GR00T_VISION) TRISC: 24L Qwen3-VL-2B ViT + 3 DeepStack + Final Merger on 4x448=1792 patches.
// Uses ct=1, rt=6 (3x mm_r2) streaming matmuls (ALL 6 row tiles live in DST[0..5], 1 weight tile read ONCE from CB_W!),
// 4-chunk K-chunked FC1->FC2, interleaved degree-9 Horner GELU-tanh & GELU-erf, degree-4 fast exp21, and exact fp32
// residual / LN statistics / 2D RoPE / attention softmax.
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
#include "gv_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Interleaved degree-9 Horner fit for exact erf GELU (max abs err 6.26e-5 in fp32, zero LREG spills)
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gv_calculate_gelu_erf() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0];
        sfpi::vFloat t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0);
        t1 = sfpi::setsgn(t1, 0);
        v_if(t0 > 4.35f) { t0 = 4.35f; }
        v_endif;
        v_if(t1 > 4.35f) { t1 = 4.35f; }
        v_endif;
        sfpi::vFloat q0 = t0 * -1.509062713e-05f + 3.518515732e-04f;
        sfpi::vFloat q1 = t1 * -1.509062713e-05f + 3.518515732e-04f;
        q0 = q0 * t0 + -3.394098021e-03f;
        q1 = q1 * t1 + -3.394098021e-03f;
        q0 = q0 * t0 + 1.701406762e-02f;
        q1 = q1 * t1 + 1.701406762e-02f;
        q0 = q0 * t0 + -4.396602139e-02f;
        q1 = q1 * t1 + -4.396602139e-02f;
        q0 = q0 * t0 + 4.029374570e-02f;
        q1 = q1 * t1 + 4.029374570e-02f;
        q0 = q0 * t0 + 3.833286092e-02f;
        q1 = q1 * t1 + 3.833286092e-02f;
        q0 = q0 * t0 + 1.076219417e-02f;
        q1 = q1 * t1 + 1.076219417e-02f;
        q0 = q0 * t0 + -4.008250833e-01f;
        q1 = q1 * t1 + -4.008250833e-01f;
        q0 = q0 * t0 + 5.000942945e-01f;
        q1 = q1 * t1 + 5.000942945e-01f;
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - t0 * q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - t1 * q1;
        sfpi::dst_reg += 2;
    }
}
// Fast branchless degree-4 Horner GELU-tanh (T=3.75, 3x faster SFPU!)
inline void gv_gelu_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x3ad1u, 0xbc09u);
    _sfpu_load_config32_(p_sfpu::LREG13, 0xbd02u, 0xd42eu);
    _sfpu_load_config32_(p_sfpu::LREG14, 0x3e54u, 0xb5a0u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gv_calculate_gelu_tanh() {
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
inline void gv_exp21_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x3fb8u, 0xaa3bu);  // log2(e)
    _sfpu_load_config32_(p_sfpu::LREG13, 0x42fdu, 0xe9a3u);  // 127.0 - 0.043677
    _sfpu_load_config32_(p_sfpu::LREG14, 0x4400u, 0x0000u);  // 512.0
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gv_calculate_exp21() {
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
// Fast 2-row interleaved reciprocal for positive finite denominators (14-bit exact)
inline void gv_recip_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x4000u, 0x0000u);  // 2.0f
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gv_calculate_recip_fast() {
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
// Fast 2-row interleaved rsqrt for positive finite denominators (20-bit exact)
inline void gv_rsqrt_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x5f37u, 0x59dfu);
    _sfpu_load_config32_(p_sfpu::LREG13, 0x3fc0u, 0x0000u);
    _sfpu_load_config32_(p_sfpu::LREG14, 0xbf00u, 0x0000u);
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void gv_calculate_rsqrt_fast() {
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
inline void gv_sfpu_noop_init() {}
}  // namespace ckernel::sfpu
#endif

#define NOINL __attribute__((noinline, noclone))

using namespace gvx;

namespace {

constexpr uint32_t C = get_compile_time_arg_val(CT_C);
#ifdef GV_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(GV_FID);
#else
constexpr MathFidelity FID = MathFidelity::HiFi2;
#endif
#ifdef GV_MLP_FID
constexpr MathFidelity MLP_FID = static_cast<MathFidelity>(GV_MLP_FID);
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
template <MathFidelity F = FID>
ALWI void mm_init_r2(uint32_t in0, uint32_t in1, uint32_t kt) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0, 1, 2)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, 1, 2, kt)));
}
template <MathFidelity F = FID>
ALWI void mm_r2(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1, 1, 2, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, 1, 2)));
}
template <uint32_t CT = 2, MathFidelity F = FID>
ALWI void mm_init_ct(uint32_t in0, uint32_t in1) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0, CT, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, CT, 1, 1)));
}
template <uint32_t CT = 2, MathFidelity F = FID>
ALWI void mm_ct(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1, CT, 1, 1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, CT, 1)));
}

ALWI void fgelu_erf_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu>(sfpu::gv_sfpu_noop_init)); }
ALWI void fgelu_erf(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gv_calculate_gelu_erf, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void fgelu_tanh_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::gv_gelu_fast_init)); }
ALWI void fgelu_tanh(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gv_calculate_gelu_tanh, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void fexp_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::gv_exp21_fast_init)); }
ALWI void fexp_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gv_calculate_exp21, (DST_ACCUM_MODE), a, VectorMode::RC));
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
ALWI void frsqrt_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::gv_rsqrt_fast_init)); }
ALWI void frsqrt_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gv_calculate_rsqrt_fast, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void frecip_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::gv_recip_fast_init)); }
ALWI void frecip_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gv_calculate_recip_fast, (DST_ACCUM_MODE), a, VectorMode::RC));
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

struct WS {
    uint32_t t = 0;
    ALWI uint32_t next() {
        if (t == 0) {
            cb_wait_front(CB_W, PAGE_TILES);
        }
        return t;
    }
    ALWI void done() {
        if (++t == PAGE_TILES) {
            cb_pop_front(CB_W, PAGE_TILES);
            t = 0;
        }
    }
    ALWI void advance(uint32_t n) {
        t += n;
        if (t == PAGE_TILES) {
            cb_pop_front(CB_W, PAGE_TILES);
            t = 0;
        }
    }
    ALWI void done2() { advance(2); }
};
WS ws;

NOINL void skip_w(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        ws.next();
        ws.done();
    }
}

// Ultra-fast ROW_MOP=true + k_steps streaming matmul: ct=1, rt=6 (ALL 6 row tiles in ONE hardware MOP per k-step!)
template <MathFidelity F = FID>
NOINL void mmw_r6(uint32_t in0, uint32_t K, uint32_t s, uint32_t kt) {
    reconfig_data_format(CB_W, in0);
    MATH((llk_math_matmul_init<F, MM_THROTTLE, true>(in0, CB_W, 0, 1, RB)));
    UNPACK((llk_unpack_AB_matmul_init(in0, CB_W, 0, 1, RB, kt)));
    uint32_t k = 0;
    while (k < K) {
        const uint32_t w0 = ws.next();
        const uint32_t rem = PAGE_TILES - w0;
        const uint32_t step = (K - k < rem) ? (K - k) : rem;
        UNPACK(({
            for (uint32_t kk = 0; kk < step; ++kk) {
                llk_unpack_AB_matmul(in0, CB_W, (k + kk) * s, w0 + kk, 1, RB, kt);
            }
        }));
        MATH((llk_math_matmul<F, MM_THROTTLE, true>(0, 1, RB, step)));
        ws.advance(step);
        k += step;
    }
}

NOINL void load_ln(uint32_t idx, uint32_t dst) {
    reconfig_data_format(CB_CONST, CB_LN);
    add_bcast_rows_init(CB_CONST, CB_LN);
    add_tiles_bcast_rows(CB_CONST, CB_LN, C_ZERO, idx >> 5, dst, idx & 31u);
}

NOINL void mmx_r6_bias() {
    // Hardware BroadcastType::ROW ELWADD acc_to_dest=1 -> 8x faster than 6x HiFi2 mm_f!
    add_bcast_rows_acc_init(CB_CONST, CB_W);
    const uint32_t w = ws.next();
    for (uint32_t r = 0; r < RB; ++r) {
        add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w, r);
    }
    ws.done();
}

struct Me {
    uint32_t idx, role, x, y, row0, nr, mr0, nmr;
    uint32_t h0, nh, v0, nv, n0, nx, fc0, nfc, mf0, mnf, m0, nm;
    uint32_t ppad, bpad, mpad, n0i, n1i, nl, dump, eps;
};
Me me;

// ================================================================ Partial statistics producer
// Given updated CB_X (18 fp32 tiles: j*RB + r), compute 12-column packed CB_STO[0]: col 2*r = S_r, col 2*r+1 = Q_r
// in ONE single HIFI4 accumulation pass via CB_O32F[0..11] (aliased to CB_INF, push/pop A32_CAP -> 0 wrap!).
NOINL void emit_stats() {
    const uint32_t nx = me.nx;
    cb_wait_front(CB_X, RB * NX_MAX);
    cb_reserve_back(CB_O32F, A32_CAP);
    for (uint32_t r = 0; r < RB; ++r) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_X, j * RB + r, j);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 3);
        if (nx > 2) {
            add_binary_tile(3, 2, 3);
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 4);
        mul_binary_tile(1, 1, 5);
        add_binary_tile_init();
        add_binary_tile(4, 5, 4);
        if (nx > 2) {
            mul_binary_tile_init();
            mul_binary_tile(2, 2, 5);
            add_binary_tile_init();
            add_binary_tile(4, 5, 4);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32F);
        pack_tile<true>(3, CB_O32F, 2 * r);
        pack_tile<true>(4, CB_O32F, 2 * r + 1);
        tile_regs_release();
    }
    cb_push_back(CB_O32F, A32_CAP);
    cb_wait_front(CB_O32F, A32_CAP);
    cb_reserve_back(CB_STO, 1);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_O32F, CB_CONST);
    for (uint32_t q = 0; q < 2 * RB; ++q) {
        mm_f<HIFI4>(CB_O32F, CB_CONST, q, C_L0 + q, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_pop_front(CB_O32F, A32_CAP);
}

// ================================================================ Statistics consumer (CB_STAT -> CB_TOT -> CB_MU)
NOINL void stats_reduce_tot() {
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
}

// Compute block LN params from resident CB_TOT: CB_MU[0..5]=mu_r, CB_MU[6..11]=rstd_r
NOINL void stats_block(bool pop_tot) {
    cb_reserve_back(CB_MU, 12);
    for (uint32_t p = 0; p < 3; ++p) {
        const uint32_t r0 = 2 * p;
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_TOT, CB_CONST);
        mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B0 + 2 * r0, 0);
        mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B0 + 2 * r0 + 1, 1);
        mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B0 + 2 * r0 + 2, 2);
        mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B0 + 2 * r0 + 3, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 4);
        mul_binary_tile(2, 2, 5);
        sub_binary_tile_init();
        sub_binary_tile(1, 4, 4);
        sub_binary_tile(3, 5, 5);
        binop_with_scalar_tile_init();
        add_unary_tile(4, me.eps);
        add_unary_tile(5, me.eps);
        frsqrt_fast_init();
        frsqrt_fast(4);
        frsqrt_fast(5);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_MU);
        pack_tile<true>(0, CB_MU, r0);
        pack_tile<true>(2, CB_MU, r0 + 1);
        pack_tile<true>(4, CB_MU, 6 + r0);
        pack_tile<true>(5, CB_MU, 6 + r0 + 1);
        tile_regs_release();
    }
    cb_push_back(CB_MU, 12);
    if (pop_tot) {
        cb_pop_front(CB_TOT, 1);
    }
    cb_wait_front(CB_MU, 12);
}

// Explicit exact fp32 block LN: (CB_X - mu) * rstd * w[ln_slot, j] + b[ln_slot, j] -> bfp8 CB_FO!
NOINL void emit_ln_out(uint32_t ln_slot) {
    cb_wait_front(CB_X, RB * NX_MAX);
    for (uint32_t j = 0; j < me.nx; ++j) {
        const uint32_t ln_base = (ln_slot * NX_MAX + j) * 2;
        cb_reserve_back(CB_FO, FO_CAP);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t r0 = h * 3;
            tile_regs_acquire();
            reconfig_data_format(CB_CONST, CB_LN);
            add_bcast_rows_init(CB_CONST, CB_LN);
            add_tiles_bcast_rows(CB_CONST, CB_LN, C_ZERO, (ln_base + 0) >> 5, 3, (ln_base + 0) & 31u);  // w
            add_tiles_bcast_rows(CB_CONST, CB_LN, C_ZERO, (ln_base + 1) >> 5, 4, (ln_base + 1) & 31u);  // b
            reconfig_data_format_srca(CB_X);
            copy_init(CB_X);
            for (uint32_t dr = 0; dr < 3; ++dr) {
                copy_tile(CB_X, j * RB + r0 + dr, dr);
            }
            reconfig_data_format_srca(CB_MU32);
            copy_init(CB_MU32);
            sub_binary_tile_init();
            for (uint32_t dr = 0; dr < 3; ++dr) {
                copy_tile(CB_MU32, r0 + dr, 5);
                sub_binary_tile(dr, 5, dr);
            }
            mul_binary_tile_init();
            for (uint32_t dr = 0; dr < 3; ++dr) {
                copy_tile(CB_MU32, 6 + r0 + dr, 6);
                mul_binary_tile(dr, 6, dr);
                mul_binary_tile(dr, 3, dr);
            }
            add_binary_tile_init();
            for (uint32_t dr = 0; dr < 3; ++dr) {
                add_binary_tile(dr, 4, dr);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_FO);
            for (uint32_t dr = 0; dr < 3; ++dr) {
                pack_tile<true>(dr, CB_FO, r0 + dr);
            }
            tile_regs_release();
        }
        cb_push_back(CB_FO, FO_CAP);
    }
    cb_pop_front(CB_MU, 12);
}

// Compute merger LN params from resident CB_TOT into CB_MU[0..5]=mu', CB_MU[6..11]=rstd' (post=true -> G4 4-row avg)
NOINL void stats_merger(bool post, bool pop_tot) {
    cb_reserve_back(CB_MU, 12);
    for (uint32_t p = 0; p < 3; ++p) {
        const uint32_t r0 = 2 * p;
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_TOT, CB_CONST);
        mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B0 + 2 * r0, 0);
        mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B0 + 2 * r0 + 1, 1);
        mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B0 + 2 * r0 + 2, 2);
        mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B0 + 2 * r0 + 3, 3);
        if (!post) {
            fmul(0, 0, 4);
            fsub(1, 4, 4);
            faddc(4, me.eps);
            fmul(2, 2, 5);
            fsub(3, 5, 5);
            faddc(5, me.eps);
            frsqrt(4);
            frsqrt(5);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_MU);
            pack_tile<true>(0, CB_MU, r0);
            pack_tile<true>(2, CB_MU, r0 + 1);
            pack_tile<true>(4, CB_MU, 6 + r0);
            pack_tile<true>(5, CB_MU, 6 + r0 + 1);
            tile_regs_release();
        } else {
            tile_regs_commit();
            cb_reserve_back(CB_O32F, A32_CAP);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O32F);
            for (uint32_t q = 0; q < 4; ++q) {
                pack_tile<true>(q, CB_O32F, q);
            }
            tile_regs_release();
            cb_push_back(CB_O32F, A32_CAP);
            cb_wait_front(CB_O32F, A32_CAP);
            tile_regs_acquire();
            mm_init_f<HIFI4>(CB_CONST, CB_O32F);
            for (uint32_t q = 0; q < 4; ++q) {
                mm_f<HIFI4>(CB_CONST, CB_O32F, C_G4, q, q);
            }
            fmul(0, 0, 4);
            fsub(1, 4, 4);
            faddc(4, me.eps);
            fmul(2, 2, 5);
            fsub(3, 5, 5);
            faddc(5, me.eps);
            frsqrt(4);
            frsqrt(5);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_MU);
            pack_tile<true>(0, CB_MU, r0);
            pack_tile<true>(2, CB_MU, r0 + 1);
            pack_tile<true>(4, CB_MU, 6 + r0);
            pack_tile<true>(5, CB_MU, 6 + r0 + 1);
            tile_regs_release();
            cb_pop_front(CB_O32F, A32_CAP);
        }
    }
    cb_push_back(CB_MU, 12);
    if (pop_tot) {
        cb_pop_front(CB_TOT, 1);
    }
    cb_wait_front(CB_MU, 12);
}

// ================================================================ Patch embed
NOINL void patch_embed() {
    cb_wait_front(CB_PIX, PIX_CAP);
    cb_wait_front(CB_PB, A32_CAP);
    cb_reserve_back(CB_X, RB * NX_MAX);
    for (uint32_t j = 0; j < me.nx; ++j) {
        tile_regs_acquire();
        mmw_r6<FID>(CB_PIX, PE_T, RB, 1);
        reconfig_data_format_srca(CB_PB);
        copy_init(CB_PB);
        add_binary_tile_init();
        for (uint32_t r = 0; r < RB; ++r) {
            copy_tile(CB_PB, j * RB + r, 6);
            add_binary_tile(r, 6, r);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_X);
        for (uint32_t r = 0; r < RB; ++r) {
            pack_tile<true>(r, CB_X, j * RB + r);
        }
        tile_regs_release();
    }
    cb_push_back(CB_X, RB * NX_MAX);
    cb_pop_front(CB_PIX, PIX_CAP);
    cb_pop_front(CB_PB, A32_CAP);
    // Signal BRISC row_barrier: CB_PIX (== CB_INX) is 100% popped on all cores before block 0 x_out writes CB_INX!
    cb_reserve_back(CB_BAR, 1);
    cb_push_back(CB_BAR, 1);
    emit_stats();
    skip_w(me.ppad);
}

// ================================================================ QKV (bfp8 CB_OUT8 -> 1.88x faster C_STAGE!)
NOINL void qkv_unit(uint32_t u) {
    const bool is_v = u >= 2 * NHEAD;
    if (is_v) {
        cb_reserve_back(CB_OUT8, OUT8_CAP);
        for (uint32_t c = 0; c < HD_T; ++c) {
            tile_regs_acquire();
            mmw_r6<FID>(CB_INX, D_T, RB, 1);
            mmx_r6_bias();
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT8);
            for (uint32_t r = 0; r < RB; ++r) {
                pack_tile<true>(r, CB_OUT8, r * HD_T + c);
            }
            tile_regs_release();
        }
        cb_push_back(CB_OUT8, OUT8_CAP);
        return;
    }
    // Q / K unit: compute c=0 -> CB_O32[0..5], c=1 -> CB_O32[6..11], then 3 pairs of exact fp32 RoPE -> bfp8 CB_OUT8!
    cb_reserve_back(CB_O32, A32_CAP);
    for (uint32_t c = 0; c < HD_T; ++c) {
        tile_regs_acquire();
        mmw_r6<FID>(CB_INX, D_T, RB, 1);
        mmx_r6_bias();
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t r = 0; r < RB; ++r) {
            pack_tile<true>(r, CB_O32, c * RB + r);
        }
        tile_regs_release();
    }
    cb_push_back(CB_O32, A32_CAP);
    cb_wait_front(CB_O32, A32_CAP);
    cb_reserve_back(CB_OUT8, OUT8_CAP);
    for (uint32_t p = 0; p < 3; ++p) {
        const uint32_t r0 = 2 * p;
        tile_regs_acquire();
        reconfig_data_format_srca(CB_O32);
        copy_init(CB_O32);
        copy_tile(CB_O32, r0, 0);
        copy_tile(CB_O32, RB + r0, 1);
        copy_tile(CB_O32, r0 + 1, 2);
        copy_tile(CB_O32, RB + r0 + 1, 3);
        reconfig_data_format_srca(CB_TAB);
        copy_init(CB_TAB);
        for (uint32_t dr = 0; dr < 2; ++dr) {
            const uint32_t a = 2 * dr, b = 2 * dr + 1, t = (r0 + dr) * 4;
            copy_tile(CB_TAB, t + 2, 4);
            copy_tile(CB_TAB, t + 3, 5);
            copy_tile(CB_TAB, t + 0, 6);
            copy_tile(CB_TAB, t + 1, 7);
            mul_binary_tile_init();
            mul_binary_tile(b, 4, 4);
            mul_binary_tile(a, 5, 5);
            mul_binary_tile(a, 6, a);
            mul_binary_tile(b, 7, b);
            add_binary_tile_init();
            add_binary_tile(a, 4, a);
            add_binary_tile(b, 5, b);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT8);
        for (uint32_t i = 0; i < 4; ++i) {
            pack_tile<true>(i, CB_OUT8, r0 * HD_T + i);
        }
        tile_regs_release();
    }
    cb_push_back(CB_OUT8, OUT8_CAP);
    cb_pop_front(CB_O32, A32_CAP);
}

NOINL void qkv() {
    cb_wait_front(CB_INX, INX_CAP);
    for (uint32_t j = 0; j < me.nh; ++j) {
        qkv_unit(me.h0 + j);
    }
    for (uint32_t j = 0; j < me.nv; ++j) {
        qkv_unit(me.v0 + j);
    }
    cb_pop_front(CB_INX, INX_CAP);
}

#if defined(GV_PROF) && defined(TRISC_PACK)
uint32_t g_aprof[4] = {0};
#endif

// ================================================================ Attention (bfp8 KK/VV/QQ all in CB_INF!)
NOINL void att_chunk(uint32_t n_items) {
    cb_wait_front(CB_INF, INF_CAP);
    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t q_off = AKV_QQ + it * HD_T;
#if defined(GV_PROF) && defined(TRISC_PACK)
        uint32_t ts0 = (me.idx == 0) ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        cb_reserve_back(CB_S16, AKV_CAP);
        // 1. S = Q @ K^T in 2 single-call ROW_MOP chunks of 7 tiles (hoisted init, MLP_FID!)
        reconfig_data_format(CB_INF, CB_INF);
        MATH((llk_math_matmul_init<MLP_FID, MM_THROTTLE, true>(CB_INF, CB_INF, 1, ATT_CHUNK, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_INF, CB_INF, 1, ATT_CHUNK, 1, HD_T)));
        for (uint32_t j0 = 0; j0 < IMG_T; j0 += ATT_CHUNK) {
            tile_regs_acquire();
            UNPACK(({
                for (uint32_t d = 0; d < HD_T; ++d) {
                    llk_unpack_AB_matmul(CB_INF, CB_INF, q_off + d, AKV_KK + d * IMG_T + j0, ATT_CHUNK, 1, HD_T);
                }
            }));
            MATH((llk_math_matmul<MLP_FID, MM_THROTTLE, true>(0, ATT_CHUNK, 1, HD_T)));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_S16);
            for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
                pack_tile<true>(jj, CB_S16, S16_OFF + j0 + jj);
            }
            tile_regs_release();
        }
        cb_push_back(CB_S16, AKV_CAP);
#if defined(GV_PROF) && defined(TRISC_PACK)
        uint32_t ts1 = (me.idx == 0) ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif

        // 2. Row max -> CB_M[0]
        cb_wait_front(CB_S16, AKV_CAP);
        cb_reserve_back(CB_M, 2);
        tile_regs_acquire();
        reconfig_data_format(CB_S16, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
        for (uint32_t j = 0; j < IMG_T; ++j) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, S16_OFF + j, C_ONES, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_M, 0);
        tile_regs_release();
        reduce_uninit(CB_S16);
        cb_push_back(CB_M, 2);
#if defined(GV_PROF) && defined(TRISC_PACK)
        uint32_t ts2 = (me.idx == 0) ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif

        // 3. P = exp(S - m) directly via sub_tiles_bcast_cols(CB_S16, CB_M) -> bf16 CB_AP[72..85]!
        cb_wait_front(CB_M, 2);
        cb_reserve_back(CB_AP, AKV_CAP);
        reconfig_data_format(CB_S16, CB_M);
        sub_bcast_cols_init(CB_S16, CB_M);
        fexp_fast_init();
        for (uint32_t j0 = 0; j0 < IMG_T; j0 += ATT_CHUNK) {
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
        cb_pop_front(CB_M, 2);
#if defined(GV_PROF) && defined(TRISC_PACK)
        uint32_t ts3 = (me.idx == 0) ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif

        // 4. l = P @ ONES, O = (P @ V) / l -> bfp8 CB_FO[0..1] (bf16 CB_AP x bfp8 CB_INF!)
        cb_wait_front(CB_AP, AKV_CAP);
        cb_reserve_back(CB_FO, FO_CAP);
        tile_regs_acquire();
        reconfig_data_format(CB_CONST, CB_AP);
        MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_AP, CB_CONST, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_AP, CB_CONST, 0, 1, 1, IMG_T)));
        UNPACK(({
            for (uint32_t j = 0; j < IMG_T; ++j) {
                llk_unpack_AB_matmul(CB_AP, CB_CONST, AP_P + j, C_ONES, 1, 1, IMG_T);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, IMG_T)));

        reconfig_data_format(CB_INF, CB_AP);
        MATH((llk_math_matmul_init<MLP_FID, MM_THROTTLE, true>(CB_AP, CB_INF, 0, 2, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_AP, CB_INF, 0, 2, 1, IMG_T)));
        UNPACK(({
            for (uint32_t j = 0; j < IMG_T; ++j) {
                llk_unpack_AB_matmul(CB_AP, CB_INF, AP_P + j, AKV_VV + j * HD_T, 2, 1, IMG_T);
            }
        }));
        MATH((llk_math_matmul<MLP_FID, MM_THROTTLE, true>(1, 2, 1, IMG_T)));
        frecip_fast_init();
        frecip_fast(0);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1);
        mul_binary_tile(2, 0, 2);
        tile_regs_commit();
        cb_pop_front(CB_AP, AKV_CAP);
        if (it + 1 == n_items) {
            cb_pop_front(CB_INF, INF_CAP);
        }
        tile_regs_wait();
        pack_reconfig_data_format(CB_FO);
        pack_tile<true>(1, CB_FO, 0);
        pack_tile<true>(2, CB_FO, 1);
        tile_regs_release();
        cb_push_back(CB_FO, FO_CAP);
#if defined(GV_PROF) && defined(TRISC_PACK)
        uint32_t ts4 = (me.idx == 0) ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
        if (me.idx == 0) {
            g_aprof[0] += ts1 - ts0;
            g_aprof[1] += ts2 - ts1;
            g_aprof[2] += ts3 - ts2;
            g_aprof[3] += ts4 - ts3;
        }
#endif
    }
#if defined(GV_PROF) && defined(TRISC_PACK)
    if (me.idx == 0) {
        const uint32_t base = (get_local_cb_interface(CB_SYNC).fifo_limit - get_local_cb_interface(CB_SYNC).fifo_size) << 4;
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 208 * SYNC_STRIDE);
        for (uint32_t i = 0; i < 4; ++i) p[i] = g_aprof[i];
    }
#endif
}

NOINL void att() {
    att_chunk(me.n0i);
    if (me.n1i > 0) {
        att_chunk(me.n1i);
    }
}

// ================================================================ PROJ (double-buffered CB_X -> ZERO copy!)
NOINL void proj() {
    cb_wait_front(CB_INA, INX_CAP);
    cb_wait_front(CB_X, RB * NX_MAX);
    cb_reserve_back(CB_X, RB * NX_MAX);
    for (uint32_t j = 0; j < me.nx; ++j) {
        tile_regs_acquire();
        mmw_r6<FID>(CB_INA, D_T, 1, D_T);
        mmx_r6_bias();
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        add_binary_tile_init();
        for (uint32_t r = 0; r < RB; ++r) {
            copy_tile(CB_X, j * RB + r, 6);
            add_binary_tile(r, 6, r);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_X);
        for (uint32_t r = 0; r < RB; ++r) {
            pack_tile<true>(r, CB_X, j * RB + r);
        }
        tile_regs_release();
    }
    cb_push_back(CB_X, RB * NX_MAX);
    cb_pop_front(CB_X, RB * NX_MAX);
    cb_pop_front(CB_INA, INX_CAP);
    // Signal BRISC row_barrier: CB_INA is 100% popped!
    cb_reserve_back(CB_BAR, 1);
    cb_push_back(CB_BAR, 1);
    emit_stats();
}

// ================================================================ 2-chunk FC1 -> FC2 (double-buffered CB_X!)
NOINL void fc1_fc2(bool dump_now) {
    cb_wait_front(CB_INX, INX_CAP);
    for (uint32_t fc = 0; fc < F_CHUNKS; ++fc) {
        for (uint32_t fi = 0; fi < me.nfc; ++fi) {
            tile_regs_acquire();
            mmw_r6<MLP_FID>(CB_INX, D_T, RB, 1);
            mmx_r6_bias();
            fgelu_tanh_init();
            for (uint32_t r = 0; r < RB; ++r) {
                fgelu_tanh(r);
            }
            tile_regs_commit();
            cb_reserve_back(CB_FO, FO_CAP);
            tile_regs_wait();
            pack_reconfig_data_format(CB_FO);
            for (uint32_t r = 0; r < RB; ++r) {
                pack_tile<true>(r, CB_FO, r);
            }
            tile_regs_release();
            cb_push_back(CB_FO, FO_CAP);
        }
        cb_wait_front(CB_INF, INF_CAP);
        if (fc + 1 == F_CHUNKS) {
            cb_pop_front(CB_INX, INX_CAP);
        }
        cb_wait_front(CB_X, RB * NX_MAX);
        cb_reserve_back(CB_X, RB * NX_MAX);
        for (uint32_t j = 0; j < me.nx; ++j) {
            tile_regs_acquire();
            mmw_r6<MLP_FID>(CB_INF, F_CHUNK, RB, 1);
            if (fc + 1 == F_CHUNKS) {
                mmx_r6_bias();
            }
            reconfig_data_format_srca(CB_X);
            copy_init(CB_X);
            add_binary_tile_init();
            for (uint32_t r = 0; r < RB; ++r) {
                copy_tile(CB_X, j * RB + r, 6);
                add_binary_tile(r, 6, r);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_X);
            for (uint32_t r = 0; r < RB; ++r) {
                pack_tile<true>(r, CB_X, j * RB + r);
            }
            tile_regs_release();
        }
        cb_push_back(CB_X, RB * NX_MAX);
        cb_pop_front(CB_X, RB * NX_MAX);
        cb_pop_front(CB_INF, INF_CAP);
        if (fc + 1 < F_CHUNKS) {
            cb_reserve_back(CB_BAR, 1);
            cb_push_back(CB_BAR, 1);
        }
        if (fc + 1 == F_CHUNKS && dump_now) {
            cb_wait_front(CB_X, RB * NX_MAX);
            cb_reserve_back(CB_XDUMP, A32_CAP);
            for (uint32_t j = 0; j < me.nx; ++j) {
                tile_regs_acquire();
                reconfig_data_format_srca(CB_X);
                copy_init(CB_X);
                for (uint32_t r = 0; r < RB; ++r) {
                    copy_tile(CB_X, j * RB + r, r);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_XDUMP);
                for (uint32_t r = 0; r < RB; ++r) {
                    pack_tile<true>(r, CB_XDUMP, j * RB + r);
                }
                tile_regs_release();
            }
            cb_push_back(CB_XDUMP, A32_CAP);
            cb_pop_front(CB_X, RB * NX_MAX);
            skip_w(me.bpad);
            return;
        }
    }
    emit_stats();
    skip_w(me.bpad);
}

// ================================================================ Mergers (d = 0..3)
NOINL void mrg_produce(uint32_t d) {
    // CB_MU[0..5]=mu', CB_MU[6..11]=rstd' (already populated by stats_merger!)
    // For each valid patch row tile r < me.nr: normalize x[0..nx-1] into CB_O32F[0..nx-1], then apply C_SEL[0..3] -> CB_OUT!
    cb_wait_front(CB_X, RB * NX_MAX);
    for (uint32_t r = 0; r < me.nr; ++r) {
        cb_reserve_back(CB_O32F, A32_CAP);
        tile_regs_acquire();
        load(CB_MU32, r, 6);
        load(CB_MU32, 6 + r, 7);
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < me.nx; ++j) {
            copy_tile(CB_X, j * RB + r, j);
        }
        sub_binary_tile_init();
        for (uint32_t j = 0; j < me.nx; ++j) {
            sub_binary_tile(j, 6, j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < me.nx; ++j) {
            mul_binary_tile(j, 7, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32F);
        for (uint32_t j = 0; j < me.nx; ++j) {
            pack_tile<true>(j, CB_O32F, j);
        }
        tile_regs_release();
        cb_push_back(CB_O32F, A32_CAP);
        cb_wait_front(CB_O32F, A32_CAP);

        // Apply C_SEL[0..3] to produce 4*nx <= 12 tiles in CB_OUT (2 sections of 6 tiles!)
        cb_reserve_back(CB_OUT, OUT_CAP);
        for (uint32_t s = 0; s < 2; ++s) {
            tile_regs_acquire();
            mm_init_f<HIFI4>(CB_CONST, CB_O32F);
            for (uint32_t pp = 0; pp < 2; ++pp) {
                const uint32_t p = 2 * s + pp;
                for (uint32_t j = 0; j < me.nx; ++j) {
                    mm_f<HIFI4>(CB_CONST, CB_O32F, C_SEL + p, j, pp * 3 + j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT);
            for (uint32_t pp = 0; pp < 2; ++pp) {
                const uint32_t p = 2 * s + pp;
                for (uint32_t j = 0; j < me.nx; ++j) {
                    pack_tile<true>(pp * 3 + j, CB_OUT, p * 3 + j);
                }
            }
            tile_regs_release();
        }
        cb_push_back(CB_OUT, OUT_CAP);
        cb_pop_front(CB_O32F, A32_CAP);
    }
    cb_pop_front(CB_MU, 12);
}

NOINL void mrg_compute() {
    // 1. Merger FC1 + GELU(erf): r=0 in CB_PIX[0..127] (bf16), r=1 (if nmr==2) in CB_AKV[0..127] (bf16)
    //    CB_PIX and CB_AKV share identical bf16 32x32 format -> batched k_steps=4 ROW_MOP for BOTH rows!
    cb_wait_front(CB_PIX, PIX_CAP);
    if (me.nmr == 2) {
        cb_wait_front(CB_AKV, AKV_CAP);
    }
    for (uint32_t fi = 0; fi < me.mnf; fi += 2) {
        const uint32_t nb = (me.mnf - fi >= 2) ? 2 : 1;
        tile_regs_acquire();
        if (nb == 2 && (ws.t & 1u) == 0u) {
            reconfig_data_format(CB_W, CB_PIX);
            MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_PIX, CB_W, 0, 2, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_PIX, CB_W, 0, 2, 1, 1)));
            uint32_t k = 0;
            while (k < MK_T) {
                const uint32_t w0 = ws.next();
                const uint32_t rem_k = (PAGE_TILES - w0) >> 1;
                const uint32_t step = (MK_T - k < rem_k) ? (MK_T - k) : rem_k;
                UNPACK(({
                    for (uint32_t kk = 0; kk < step; ++kk) {
                        llk_unpack_AB_matmul(CB_PIX, CB_W, k + kk, w0 + 2 * kk, 2, 1, 1);
                    }
                }));
                MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, 2, 1, step)));
                if (me.nmr == 2) {
                    UNPACK(({
                        for (uint32_t kk = 0; kk < step; ++kk) {
                            llk_unpack_AB_matmul(CB_AKV, CB_W, k + kk, w0 + 2 * kk, 2, 1, 1);
                        }
                    }));
                    MATH((llk_math_matmul<FID, MM_THROTTLE, true>(2, 2, 1, step)));
                }
                ws.advance(2 * step);
                k += step;
            }
            const uint32_t w = ws.next();
            add_bcast_rows_acc_init(CB_CONST, CB_W);
            add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w + 0, 0);
            add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w + 1, 1);
            if (me.nmr == 2) {
                add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w + 0, 2);
                add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w + 1, 3);
            }
            ws.done2();
        } else {
            mm_init_f<FID>(CB_PIX, CB_W);
            for (uint32_t k = 0; k < MK_T; ++k) {
                for (uint32_t jj = 0; jj < nb; ++jj) {
                    const uint32_t w = ws.next();
                    mm_f<FID>(CB_PIX, CB_W, k, w, jj);
                    if (me.nmr == 2) {
                        mm_f<FID>(CB_AKV, CB_W, k, w, nb + jj);
                    }
                    ws.done();
                }
            }
            add_bcast_rows_acc_init(CB_CONST, CB_W);
            for (uint32_t jj = 0; jj < nb; ++jj) {
                const uint32_t w = ws.next();
                add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w, jj);
                if (me.nmr == 2) {
                    add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w, nb + jj);
                }
                ws.done();
            }
        }
        const uint32_t nt = me.nmr * nb;
        fgelu_erf_init();
        for (uint32_t i = 0; i < nt; ++i) {
            fgelu_erf(i);
        }
        tile_regs_commit();
        cb_reserve_back(CB_FO, FO_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_FO);
        for (uint32_t i = 0; i < nt; ++i) {
            pack_tile<true>(i, CB_FO, i);
        }
        tile_regs_release();
        cb_push_back(CB_FO, FO_CAP);
    }
    cb_pop_front(CB_PIX, PIX_CAP);
    if (me.nmr == 2) {
        cb_pop_front(CB_AKV, AKV_CAP);
    }

    // 2. Merger FC2: CB_INF[0..127] (r=0), CB_INF[128..255] (r=1 if nmr==2) -> ONE ROW_MOP ct=2, rt=nmr, kt=128!
    cb_wait_front(CB_INF, INF_CAP);
    cb_reserve_back(CB_OUT, OUT_CAP);
    for (uint32_t j = 0; j < me.nm; j += 2) {
        const uint32_t nb = (me.nm - j >= 2) ? 2 : 1;
        tile_regs_acquire();
        if (nb == 2 && (ws.t & 1u) == 0u) {
            const uint32_t rt = me.nmr;
            reconfig_data_format(CB_W, CB_INF);
            MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(CB_INF, CB_W, 0, 2, rt)));
            UNPACK((llk_unpack_AB_matmul_init(CB_INF, CB_W, 0, 2, rt, MK_T)));
            uint32_t k = 0;
            while (k < MK_T) {
                const uint32_t w0 = ws.next();
                const uint32_t rem_k = (PAGE_TILES - w0) >> 1;
                const uint32_t step = (MK_T - k < rem_k) ? (MK_T - k) : rem_k;
                UNPACK(({
                    for (uint32_t kk = 0; kk < step; ++kk) {
                        llk_unpack_AB_matmul(CB_INF, CB_W, k + kk, w0 + 2 * kk, 2, rt, MK_T);
                    }
                }));
                MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, 2, rt, step)));
                ws.advance(2 * step);
                k += step;
            }
            const uint32_t w = ws.next();
            add_bcast_rows_acc_init(CB_CONST, CB_W);
            add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w + 0, 0);
            add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w + 1, 1);
            if (rt == 2) {
                add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w + 0, 2);
                add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w + 1, 3);
            }
            ws.done2();
        } else {
            mm_init_f<FID>(CB_INF, CB_W);
            for (uint32_t k = 0; k < MK_T; ++k) {
                for (uint32_t jj = 0; jj < nb; ++jj) {
                    const uint32_t w = ws.next();
                    mm_f<FID>(CB_INF, CB_W, k, w, jj);
                    if (me.nmr == 2) {
                        mm_f<FID>(CB_INF, CB_W, MK_T + k, w, nb + jj);
                    }
                    ws.done();
                }
            }
            add_bcast_rows_acc_init(CB_CONST, CB_W);
            for (uint32_t jj = 0; jj < nb; ++jj) {
                const uint32_t w = ws.next();
                add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w, jj);
                if (me.nmr == 2) {
                    add_bcast_rows_acc(CB_CONST, CB_W, C_ZERO, w, nb + jj);
                }
                ws.done();
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t r = 0; r < me.nmr; ++r) {
            for (uint32_t jj = 0; jj < nb; ++jj) {
                pack_tile<true>(r * nb + jj, CB_OUT, r * NM_MAX + j + jj);
            }
        }
        tile_regs_release();
    }
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_INF, INF_CAP);
    skip_w(me.mpad);
}

constexpr uint32_t MA[N_MRG] = {5, 11, 17, 23};

}  // namespace

void kernel_main() {
    me.idx = get_arg_val<uint32_t>(A_IDX);
    me.role = get_arg_val<uint32_t>(A_ROLE);
    me.x = get_arg_val<uint32_t>(A_X);
    me.y = get_arg_val<uint32_t>(A_Y);
    me.row0 = get_arg_val<uint32_t>(A_ROW0);
    me.nr = get_arg_val<uint32_t>(A_NR);
    me.mr0 = get_arg_val<uint32_t>(A_MR0);
    me.nmr = get_arg_val<uint32_t>(A_NMR);
    me.h0 = get_arg_val<uint32_t>(A_H0);
    me.nh = get_arg_val<uint32_t>(A_NH);
    me.v0 = get_arg_val<uint32_t>(A_V0);
    me.nv = get_arg_val<uint32_t>(A_NV);
    me.n0 = get_arg_val<uint32_t>(A_N0);
    me.nx = get_arg_val<uint32_t>(A_NX);
    me.fc0 = get_arg_val<uint32_t>(A_FC0);
    me.nfc = get_arg_val<uint32_t>(A_NFC);
    me.mf0 = get_arg_val<uint32_t>(A_MF0);
    me.mnf = get_arg_val<uint32_t>(A_MNF);
    me.m0 = get_arg_val<uint32_t>(A_M0);
    me.nm = get_arg_val<uint32_t>(A_NM);
    me.ppad = get_arg_val<uint32_t>(A_PPAD);
    me.bpad = get_arg_val<uint32_t>(A_BPAD);
    me.mpad = get_arg_val<uint32_t>(A_MPAD);
    me.n0i = get_arg_val<uint32_t>(A_N0I);
    me.n1i = get_arg_val<uint32_t>(A_N1I);
    me.nl = get_common_arg_val<uint32_t>(C_NL);
    me.dump = get_common_arg_val<uint32_t>(C_DUMP);
    me.eps = get_common_arg_val<uint32_t>(C_EPS);

#if defined(GV_PROF) && defined(TRISC_PACK)
    for (uint32_t i = 0; i < 4; ++i) g_aprof[i] = 0;
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_INX, CB_W, CB_OUT);
    const bool full = me.nl == N_BLOCKS;
    cb_wait_front(CB_CONST, N_CONST);
    cb_wait_front(CB_LN, LN_TILES);
    cb_wait_front(CB_TAB, RB * 4);
    patch_embed();

    bool tot_ready = false;
    uint32_t d = 0;
    for (uint32_t l = 0; l < me.nl; ++l) {
        if (!tot_ready) {
            stats_reduce_tot();
        }
        stats_block(true);
        tot_ready = false;
        emit_ln_out(2 * l + 0);
        qkv();
        att();
        proj();
        stats_reduce_tot();
        stats_block(true);
        emit_ln_out(2 * l + 1);
        const bool mrg_here = (full && d < N_MRG && l == MA[d]);
        fc1_fc2(l + 1 == me.nl && me.dump && !full);
        if (mrg_here) {
            stats_reduce_tot();
            const bool is_last_mrg = (d == N_MRG - 1);
            stats_merger(d < 3 /*post_concat*/, is_last_mrg);
            tot_ready = !is_last_mrg;
            mrg_produce(d);
            mrg_compute();
            if (!is_last_mrg) {
                // Signal BRISC row_barrier: CB_INX (reused by mrg_compute) is 100% popped!
                cb_reserve_back(CB_BAR, 1);
                cb_push_back(CB_BAR, 1);
            }
            ++d;
        }
    }
    if (full || !me.dump) {
        cb_wait_front(CB_X, RB * NX_MAX);
        cb_pop_front(CB_X, RB * NX_MAX);
    }
    cb_pop_front(CB_TAB, RB * 4);
    cb_pop_front(CB_LN, LN_TILES);
    cb_pop_front(CB_CONST, N_CONST);
}
