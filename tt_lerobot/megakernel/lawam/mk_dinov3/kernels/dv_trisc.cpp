// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DINOV3 megakernel, TRISC: 11-layer DINOv3 ViT-B/16 (layers 0..10) + final affine-free LN -> h_t [256, 768].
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
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "dv_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void dv_calculate_gelu_erf() {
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
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void dv_calculate_exp21() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat xlog2 = sfpi::clamp(sfpi::dst_reg[0] * 1.4426950216293334961f + 127.f, 0.0f, 255.0f);
        sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
        sfpi::vInt ep = sfpi::exexp(z, sfpi::ExponentMode::Biased);
        sfpi::vFloat f = sfpi::convert<sfpi::vFloat>(sfpi::exman(z), sfpi::RoundMode::Nearest) * 1.1920928955078125e-07f;
        sfpi::vFloat q = f * 1.353495196e-02f + 5.200919136e-02f;
        q = q * f + 2.414447218e-01f;
        q = q * f + 6.930032969e-01f;
        q = q * f + 1.000002623e+00f;
        sfpi::dst_reg[0] = sfpi::setexp(q, ep);
        sfpi::dst_reg++;
    }
}
inline void dv_sfpu_noop_init() {}
}  // namespace ckernel::sfpu
#endif

#define NOINL __attribute__((noinline, noclone))

using namespace dvx;

namespace {

constexpr uint32_t C = get_compile_time_arg_val(CT_C);
#ifdef DV_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(DV_FID);
#else
constexpr MathFidelity FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity MLP_FID = MathFidelity::LoFi;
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
template <uint32_t CT, MathFidelity F = FID>
ALWI void mm_init_ct(uint32_t in0, uint32_t in1) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0, CT, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, CT, 1, 1)));
}
template <uint32_t CT, MathFidelity F = FID>
ALWI void mm_ct(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1, CT, 1, 1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, CT, 1)));
}
template <MathFidelity F = FID>
ALWI void mm_w(uint32_t in0, uint32_t t0, uint32_t t1, uint32_t dst) { mm_f<F>(in0, CB_W, t0, t1, dst); }
ALWI void fgelu_erf_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu>(sfpu::dv_sfpu_noop_init)); }
ALWI void fgelu_erf(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dv_calculate_gelu_erf, (DST_ACCUM_MODE), a, VectorMode::RC));
}
ALWI void fexp_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::dv_sfpu_noop_init)); }
ALWI void fexp_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dv_calculate_exp21, (DST_ACCUM_MODE), a, VectorMode::RC));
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
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Fast>(a);
}
NOINL void fsqrt(uint32_t a) {
    sqrt_tile_init();
    sqrt_tile(a);
}
NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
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
    template <uint32_t N>
    ALWI void done_n() {
        t += N;
        if (t == PAGE_TILES) {
            cb_pop_front(CB_W, PAGE_TILES);
            t = 0;
        }
    }
};
WS ws;

NOINL void skip_w(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        ws.next();
        ws.done();
    }
}

template <MathFidelity F = FID>
NOINL void mmw(uint32_t in0, uint32_t K, uint32_t nj) {
    if (nj == 4 && (ws.t & 3u) == 0u) {
        mm_init_ct<4, F>(in0, CB_W);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t w = ws.next();
            mm_ct<4, F>(in0, CB_W, k, w, 0);
            ws.done_n<4>();
        }
        return;
    }
    if ((nj & 1u) == 0u && (ws.t & 1u) == 0u) {
        mm_init_ct<2, F>(in0, CB_W);
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t j = 0; j < nj; j += 2) {
                const uint32_t w = ws.next();
                mm_ct<2, F>(in0, CB_W, k, w, j);
                ws.done_n<2>();
            }
        }
        return;
    }
    mm_init_f<F>(in0, CB_W);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_w<F>(in0, k, w, j);
            ws.done();
        }
    }
}

NOINL void mmx(uint32_t in0, uint32_t t0, uint32_t nj) {
    mm_init_f(in0, CB_W);
    for (uint32_t j = 0; j < nj; ++j) {
        const uint32_t w = ws.next();
        mm_w(in0, t0, w, j);
        ws.done();
    }
}

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, f0, nf, bpad, nit, it[2], nl, eps;
    bool band() const { return role & R_BAND; }
};
Me me;

// ================================================================ LayerNorm statistics (1-section fused, zero CB_TOT!)
NOINL void stats_in() {
    cb_wait_front(CB_STAT, C_MAX);
    cb_reserve_back(CB_MU, N_MU);
    tile_regs_acquire();
    mm_init_ct<2, HIFI4>(CB_STAT, CB_CONST);
    for (uint32_t c = 0; c < C; ++c) {
        mm_ct<2, HIFI4>(CB_STAT, CB_CONST, c, C_B0, 0);
    }
    fmul(0, 0, 2);
    fsub(1, 2, 2);
    faddc(2, me.eps);
    fmul(0, 0, 3);
    fsub(1, 3, 3);
    faddc(3, me.eps);
    frsqrt(2);
    fmul(3, 2, 3);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_MU);
    for (uint32_t i = 0; i < N_MU; ++i) {
        pack_tile<true>(i, CB_MU, i);
    }
    tile_regs_release();
    cb_push_back(CB_MU, N_MU);
    cb_pop_front(CB_STAT, C_MAX);

    // EXT = [-mu | std]
    cb_wait_front(CB_MU, N_MU);
    cb_reserve_back(CB_EXT, 1);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_MU, CB_CONST);
    mm_f<HIFI4>(CB_MU, CB_CONST, MU_MU, C_DM, 0);
    mm_f<HIFI4>(CB_MU, CB_CONST, MU_SD, C_DS, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_EXT, 0);
    tile_regs_release();
    cb_push_back(CB_EXT, 1);
    cb_wait_front(CB_EXT, 1);
}

NOINL void stats_pop() {
    cb_pop_front(CB_MU, N_MU);
    cb_pop_front(CB_EXT, 1);
}

// ================================================================ residual
NOINL void residual_out(bool pop_old) {
    const uint32_t nx = me.nx;
    tile_regs_commit();
    if (pop_old) {
        cb_pop_front(CB_X, NX_MAX);
    }
    cb_reserve_back(CB_X, NX_MAX);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_X);
    for (uint32_t j = 0; j < nx; ++j) {
        pack_tile<true>(j, CB_X, j);
    }
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t j = 0; j < nx; ++j) {
        pack_tile<true>(j, CB_OUT, j);
    }
    tile_regs_release();
    cb_push_back(CB_X, NX_MAX);
    cb_push_back(CB_OUT, OUT_CAP);

    // S0 (3), Q0 (4)
    cb_wait_front(CB_X, NX_MAX);
    cb_reserve_back(CB_SUM, 2);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_X);
    copy_init(CB_X);
    for (uint32_t j = 0; j < nx; ++j) {
        copy_tile(CB_X, j, j);
    }
    fadd(0, 1, 3);
    fmul(0, 0, 4);
    fmul(1, 1, 7);
    fadd(4, 7, 4);
    if (nx > 2) {
        fadd(3, 2, 3);
        fmul(2, 2, 7);
        fadd(4, 7, 4);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SUM);
    pack_tile<true>(3, CB_SUM, 0);
    pack_tile<true>(4, CB_SUM, 1);
    tile_regs_release();
    cb_push_back(CB_SUM, 2);

    cb_wait_front(CB_SUM, 2);
    cb_reserve_back(CB_STO, 1);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_SUM, CB_CONST);
    mm_f<HIFI4>(CB_SUM, CB_CONST, 0, C_L0, 0);
    mm_f<HIFI4>(CB_SUM, CB_CONST, 1, C_L1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_pop_front(CB_SUM, 2);
}

NOINL void add_residual() {
    cb_wait_front(CB_X, NX_MAX);
    for (uint32_t j = 0; j < me.nx; ++j) {
        load(CB_X, j, 7);
        fadd(j, 7, j);
    }
}

NOINL void patch_embed(uint32_t ppad) {
    cb_wait_front(CB_PIX, INA_CAP);
    cb_wait_front(CB_PB, 2 * M);
    tile_regs_acquire();
    mmw(CB_PIX, PE_T, me.nx);
    for (uint32_t j = 0; j < me.nx; ++j) {
        load(CB_PB, j, 7);
        fadd(j, 7, j);
    }
    cb_pop_front(CB_PIX, INA_CAP);
    cb_pop_front(CB_PB, 2 * M);
    residual_out(false);
    skip_w(ppad);
}

// ================================================================ QKV
NOINL void qkv_unit(uint32_t u) {
    tile_regs_acquire();
    mmw(CB_INX, D_T, HD_T);
    mmx(CB_EXT, 0, HD_T);
    load(CB_MU32, MU_RS, 4);
    mul_binary_tile_init();
    mul_binary_tile(0, 4, 0);
    mul_binary_tile(1, 4, 1);
    if (u < 2 * NHEAD) {
        // 2D RoPE on (c0, c1) (identity on rows 256..287 via cos=1, sin=0)
        reconfig_data_format_srca(CB_TAB);
        copy_init(CB_TAB);
        copy_tile(CB_TAB, 2, 4);  // sinS0
        copy_tile(CB_TAB, 3, 5);  // sinS1
        copy_tile(CB_TAB, 0, 6);  // cos0
        copy_tile(CB_TAB, 1, 7);  // cos1
        mul_binary_tile_init();
        mul_binary_tile(1, 4, 4);
        mul_binary_tile(0, 5, 5);
        mul_binary_tile(0, 6, 0);
        mul_binary_tile(1, 7, 1);
        add_binary_tile_init();
        add_binary_tile(0, 4, 0);
        add_binary_tile(1, 5, 1);
    }
    tile_regs_commit();
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    pack_tile<true>(0, CB_OUT, 0);
    pack_tile<true>(1, CB_OUT, 1);
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
}

NOINL void qkv() {
    cb_wait_front(CB_INX, D_T);
    for (uint32_t j = 0; j < me.nh; ++j) {
        qkv_unit(me.h0 + j);
    }
    cb_pop_front(CB_INX, D_T);
    stats_pop();
}

// ================================================================ Attention (M = 9 key tiles, key tile 8 masked)
constexpr uint32_t ATT_CHUNK = 5;  // chunk 0: 0..4 (5 tiles), chunk 1: 5..8 (4 tiles)

NOINL void att_scores(uint32_t j0, uint32_t n) {
    mm_init_f(CB_AQ, CB_KK, 1);
    for (uint32_t jj = 0; jj < n; ++jj) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f(CB_AQ, CB_KK, d, (j0 + jj) * HD_T + d, jj);
        }
    }
    // Add padding mask to key tile 8 (cols 5..31 = -1e9)
    if (j0 <= 8 && 8 < j0 + n) {
        mm_init_f<HIFI4>(CB_CONST, CB_CONST);
        mm_f<HIFI4>(CB_CONST, CB_CONST, C_IDENT, C_MASK8, 8 - j0);
    }
}

NOINL void att_item() {
    cb_wait_front(CB_AQ, HD_T);
    cb_wait_front(CB_KK, M * HD_T);
    cb_reserve_back(CB_S16, M);
    for (uint32_t j0 = 0; j0 < M; j0 += ATT_CHUNK) {
        const uint32_t n = M - j0 < ATT_CHUNK ? M - j0 : ATT_CHUNK;
        tile_regs_acquire();
        att_scores(j0, n);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_S16);
        for (uint32_t jj = 0; jj < n; ++jj) {
            pack_tile<true>(jj, CB_S16, j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_S16, M);

    // Pass 1: rough bf16 row max m0 (eliminates huge DINOv3 register logits up to ~1e5)
    cb_wait_front(CB_S16, M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_S16, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
    for (uint32_t j = 0; j < M; ++j) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, j, C_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_S16);
    cb_push_back(CB_M, 1);
    cb_pop_front(CB_S16, M);

    cb_wait_front(CB_M, 1);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_M);
    mul_bcast_cols_init(CB_CONST, CB_M);
    mul_tiles_bcast_cols(CB_CONST, CB_M, C_ONES, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);
    cb_pop_front(CB_M, 1);

    // Residual scores R = S - m0 -> CB_A32[0..8] (fp32) & CB_S16[0..8] (bf16) for exact Pass-2 max m1
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_A32, 2 * M);
    cb_reserve_back(CB_S16, M);
    for (uint32_t j0 = 0; j0 < M; j0 += ATT_CHUNK) {
        const uint32_t n = M - j0 < ATT_CHUNK ? M - j0 : ATT_CHUNK;
        tile_regs_acquire();
        att_scores(j0, n);
        load(CB_MF, 0, 7);
        sub_binary_tile_init();
        for (uint32_t jj = 0; jj < n; ++jj) {
            sub_binary_tile(jj, 7, jj);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t jj = 0; jj < n; ++jj) {
            pack_to(jj, CB_A32, j0 + jj);
            pack_to(jj, CB_S16, j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_A32, 2 * M);
    cb_push_back(CB_S16, M);
    cb_pop_front(CB_MF, 1);

    // Pass 2: residual row max m1 (|R_max| <= 300 => bf16 error <= 1.0 => exp(R - m1) never overflows!)
    cb_wait_front(CB_S16, M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_S16, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
    for (uint32_t j = 0; j < M; ++j) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, j, C_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_S16);
    cb_push_back(CB_M, 1);
    cb_pop_front(CB_S16, M);

    cb_wait_front(CB_M, 1);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_M);
    mul_bcast_cols_init(CB_CONST, CB_M);
    mul_tiles_bcast_cols(CB_CONST, CB_M, C_ONES, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);
    cb_pop_front(CB_M, 1);

    // P = exp(R - m1) (fp32) -> CB_AP[A32_P .. A32_P + M - 1]
    cb_wait_front(CB_A32, 2 * M);
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_AP, 2 * M);
    for (uint32_t j0 = 0; j0 < M; j0 += ATT_CHUNK) {
        const uint32_t n = M - j0 < ATT_CHUNK ? M - j0 : ATT_CHUNK;
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        reconfig_data_format_srca(CB_A32);
        copy_init(CB_A32);
        for (uint32_t jj = 0; jj < n; ++jj) {
            copy_tile(CB_A32, j0 + jj, jj);
        }
        sub_binary_tile_init();
        for (uint32_t jj = 0; jj < n; ++jj) {
            sub_binary_tile(jj, 7, jj);
        }
        exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();
        for (uint32_t jj = 0; jj < n; ++jj) {
            exp_tile<false, false, InputClamping::ClampToNegative, 8, false>(jj);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_AP);
        for (uint32_t jj = 0; jj < n; ++jj) {
            pack_tile<true>(jj, CB_AP, A32_P + j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_AP, 2 * M);
    cb_pop_front(CB_A32, 2 * M);
    cb_pop_front(CB_MF, 1);

    cb_wait_front(CB_AP, 2 * M);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_AP, CB_CONST);
    for (uint32_t j = 0; j < M; ++j) {
        mm_f<HIFI4>(CB_AP, CB_CONST, A32_P + j, C_ONES, 0);
    }
    cb_wait_front(CB_VV, M * HD_T);
    mm_init_ct<2>(CB_AP, CB_VV);
    for (uint32_t j = 0; j < M; ++j) {
        mm_ct<2>(CB_AP, CB_VV, A32_P + j, j * HD_T, 1);
    }
    frecip(0);
    mul_binary_tile_init();
    mul_binary_tile(1, 0, 1);
    mul_binary_tile(2, 0, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    pack_tile<true>(1, CB_OUT, 0);
    pack_tile<true>(2, CB_OUT, 1);
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_AP, 2 * M);
    cb_pop_front(CB_AQ, HD_T);
    cb_pop_front(CB_KK, M * HD_T);
    cb_pop_front(CB_VV, M * HD_T);
}

NOINL void att() {
    for (uint32_t k = 0; k < me.nit; ++k) {
        att_item();
    }
}

// ================================================================ PROJ, FC1 (exact GELU), FC2
NOINL void proj() {
    cb_wait_front(CB_INA, INA_CAP);
    tile_regs_acquire();
    mmw(CB_INA, D_T, me.nx);
    mmx(CB_CONST, C_E0, me.nx);
    add_residual();
    cb_pop_front(CB_INA, INA_CAP);
    residual_out(true);
}

NOINL void fc1() {
    cb_wait_front(CB_INX, D_T);
    for (uint32_t fb = 0; fb < me.nf; fb += FB) {
        const uint32_t nb = me.nf - fb < FB ? me.nf - fb : FB;
        tile_regs_acquire();
        mmw<MLP_FID>(CB_INX, D_T, nb);
        mmx(CB_EXT, 0, nb);
        load(CB_MU32, MU_RS, 6);
        mul_binary_tile_init();
        for (uint32_t t = 0; t < nb; ++t) {
            mul_binary_tile(t, 6, t);
        }
        fgelu_erf_init();
        for (uint32_t t = 0; t < nb; ++t) {
            fgelu_erf(t);
        }
        tile_regs_commit();
        cb_reserve_back(CB_FO, FO_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_FO);
        for (uint32_t t = 0; t < nb; ++t) {
            pack_tile<true>(t, CB_FO, t);
        }
        tile_regs_release();
        cb_push_back(CB_FO, FO_CAP);
    }
    for (uint32_t fb = (me.nf + FB - 1) / FB; fb < FB_BLKS; ++fb) {
        cb_reserve_back(CB_FO, FO_CAP);
        cb_push_back(CB_FO, FO_CAP);
    }
    cb_pop_front(CB_INX, D_T);
    stats_pop();
}

NOINL void fc2(bool last_layer) {
    cb_wait_front(CB_INF, INF_CAP);
    tile_regs_acquire();
    mmw<MLP_FID>(CB_INF, F_T, me.nx);
    mmx(CB_CONST, C_E0, me.nx);
    add_residual();
    cb_pop_front(CB_INF, INF_CAP);
    residual_out(true);
    skip_w(me.bpad);
    if (last_layer) {
        stats_in();
        cb_wait_front(CB_INX, D_T);
        cb_pop_front(CB_INX, D_T);
        if (me.y < PATCH_M) {
            cb_wait_front(CB_X, NX_MAX);
            cb_reserve_back(CB_OUT, OUT_CAP);
            tile_regs_acquire();
            load(CB_MU32, MU_MU, 6);
            load(CB_MU32, MU_RS, 7);
            reconfig_data_format_srca(CB_X);
            copy_init(CB_X);
            for (uint32_t j = 0; j < me.nx; ++j) {
                copy_tile(CB_X, j, j);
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
            pack_reconfig_data_format(CB_OUT);
            for (uint32_t j = 0; j < me.nx; ++j) {
                pack_tile<true>(j, CB_OUT, j);
            }
            tile_regs_release();
            cb_push_back(CB_OUT, OUT_CAP);
        }
        stats_pop();
        cb_pop_front(CB_X, NX_MAX);
    }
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
    me.f0 = get_arg_val<uint32_t>(A_F0);
    me.nf = get_arg_val<uint32_t>(A_NF);
    me.bpad = get_arg_val<uint32_t>(A_BPAD);
    me.nit = get_arg_val<uint32_t>(A_NIT);
    me.it[0] = get_arg_val<uint32_t>(A_IT0);
    me.it[1] = get_arg_val<uint32_t>(A_IT1);
    me.nl = get_common_arg_val<uint32_t>(C_NL);
    me.eps = get_common_arg_val<uint32_t>(C_EPS);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_INX, CB_W, CB_OUT);
    cb_wait_front(CB_CONST, N_CONST);
    if (me.band()) {
        cb_wait_front(CB_TAB, 4);
        patch_embed(get_arg_val<uint32_t>(A_NPE) * PAGE_TILES - me.nx * PE_T);
    }
    for (uint32_t l = 0; l < me.nl; ++l) {
        if (me.band()) {
            stats_in();
            qkv();
        }
        att();
        if (me.band()) {
            proj();
            stats_in();
            fc1();
            fc2(l + 1 == me.nl);
        }
    }
}
