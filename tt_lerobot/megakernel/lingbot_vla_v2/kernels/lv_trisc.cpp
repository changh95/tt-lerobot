// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (LBV2_VISION) TRISC: Qwen3-VL-4B 24L ViT + 3 DeepStack + Final Merger (out=2560, MN_T=80, NM_MAX=8).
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
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "lv_defs.hpp"
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "lv_sfpu.hpp"
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void lv_calculate_gelu_erf() {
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
inline void lv_sfpu_noop_init() {}
}  // namespace ckernel::sfpu
#endif

#define NOINL __attribute__((noinline, noclone))

using namespace lvx;

namespace {

constexpr uint32_t C = get_compile_time_arg_val(CT_C);
#ifdef LV_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(LV_FID);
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
template <MathFidelity F = FID>
ALWI void mm_init_2x2(uint32_t in0, uint32_t in1, uint32_t kt) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0, 2, 2)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, 2, 2, kt)));
}
template <MathFidelity F = FID>
ALWI void mm_2x2(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1, 2, 2, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, 2, 2)));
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
template <MathFidelity F = FID>
ALWI void mm_w(uint32_t in0, uint32_t t0, uint32_t t1, uint32_t dst) {
    mm_f<F>(in0, CB_W, t0, t1, dst);
}
ALWI void fgelu_erf_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu>(sfpu::lv_sfpu_noop_init)); }
ALWI void fgelu_erf(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, lv_calculate_gelu_erf, (DST_ACCUM_MODE), a, VectorMode::RC));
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
    rsqrt_tile(a);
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
    ALWI void done2() {
        t += 2;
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

constexpr uint32_t NONE = 0xFFFF;
constexpr uint32_t R1(uint32_t v) { return RBK > 1 ? v : NONE; }

template <MathFidelity F = FID>
NOINL void mmw_r2(uint32_t in0, uint32_t K, uint32_t nj, uint32_t a0, uint32_t s, uint32_t kt) {
#ifdef LV_CAM1
    mm_init_f<F>(in0, CB_W);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_f<F>(in0, CB_W, a0 + k * s, w, j);
            ws.done();
        }
    }
#else
    mm_init_r2<F>(in0, CB_W, kt);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_r2<F>(in0, CB_W, a0 + k * s, w, 2 * j, kt);
            ws.done();
        }
    }
#endif
}
NOINL void mmx_r2(uint32_t in0, uint32_t t0, uint32_t t1, uint32_t nj) {
    mm_init_f(in0, CB_W);
    for (uint32_t j = 0; j < nj; ++j) {
        const uint32_t w = ws.next();
        mm_w(in0, t0, w, j * RBK);
        if (t1 != NONE) {
            mm_w(in0, t1, w, j * RBK + 1);
        }
        ws.done();
    }
}
template <MathFidelity F = FID>
NOINL void mmw1(uint32_t in0, uint32_t K, uint32_t nj, uint32_t a0) {
    if ((nj & 1u) == 0u && (ws.t & 1u) == 0u) {
        mm_init_ct<2, F>(in0, CB_W);
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t j = 0; j < nj; j += 2) {
                const uint32_t w = ws.next();
                mm_ct<2, F>(in0, CB_W, a0 + k, w, j);
                ws.done2();
            }
        }
        return;
    }
    mm_init_f<F>(in0, CB_W);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_w<F>(in0, a0 + k, w, j);
            ws.done();
        }
    }
}
NOINL void mmw(uint32_t in0, uint32_t K, uint32_t nj, uint32_t a0, uint32_t s, uint32_t a1, uint32_t d1) {
    mm_init_f(in0, CB_W);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_w(in0, a0 + k * s, w, j);
            if (a1 != NONE) {
                mm_w(in0, a1 + k * s, w, d1 + j);
            }
            ws.done();
        }
    }
}
NOINL void mmx(uint32_t in0, uint32_t t0, uint32_t t1, uint32_t nj, uint32_t d1) {
    mm_init_f(in0, CB_W);
    for (uint32_t j = 0; j < nj; ++j) {
        const uint32_t w = ws.next();
        mm_w(in0, t0, w, j);
        if (t1 != NONE) {
            mm_w(in0, t1, w, d1 + j);
        }
        ws.done();
    }
}

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, f0, nf, m0, nm, bpad, mpad, nit, it[3], nl, eps;
    bool band() const { return role & R_BAND; }
};
Me me;

NOINL void stats_in(uint32_t kind) {
    cb_wait_front(CB_STAT, C_MAX);
    cb_reserve_back(CB_MU, 8);
    tile_regs_acquire();
    mm_init_ct<2 * RBK, HIFI4>(CB_STAT, CB_CONST);
    for (uint32_t c = 0; c < C; ++c) {
        mm_ct<2 * RBK, HIFI4>(CB_STAT, CB_CONST, c, C_B0, 0);
    }
    for (uint32_t r = 0; r < RBK; ++r) {
        fmul(2 * r, 2 * r, 4 + r);
        fsub(2 * r + 1, 4 + r, 4 + r);
        faddc(4 + r, me.eps);
        fmul(2 * r, 2 * r, 6 + r);
        fsub(2 * r + 1, 6 + r, 6 + r);
        faddc(6 + r, me.eps);
    }
    frsqrt(4);
    if (RBK > 1) {
        frsqrt(5);
    }
    fmul(6, 4, 6);
    if (RBK > 1) {
        fmul(7, 5, 7);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_MU);
    for (uint32_t i = 0; i < 8; ++i) {
        pack_tile<true>(i, CB_MU, i);
    }
    tile_regs_release();
    cb_push_back(CB_MU, 8);
    cb_pop_front(CB_STAT, C_MAX);

    cb_wait_front(CB_MU, 8);
    cb_reserve_back(CB_EXT, RBK);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_MU, CB_CONST);
    for (uint32_t r = 0; r < RBK; ++r) {
        mm_f<HIFI4>(CB_MU, CB_CONST, MU_MU + 2 * r, C_DM, r);
        mm_f<HIFI4>(CB_MU, CB_CONST, MU_SD + r, C_DS, r);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_EXT);
    for (uint32_t r = 0; r < RBK; ++r) {
        pack_tile<true>(r, CB_EXT, r);
    }
    tile_regs_release();
    cb_push_back(CB_EXT, RBK);

    cb_reserve_back(CB_MU, 4);
    if (kind == 1) {
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_CONST, CB_MU);
        for (uint32_t q = 0; q < 2 * RBK; ++q) {
            mm_f<HIFI4>(CB_CONST, CB_MU, C_G4, q, q);
        }
        for (uint32_t r = 0; r < RBK; ++r) {
            fmul(2 * r, 2 * r, 4 + r);
            fsub(2 * r + 1, 4 + r, 4 + r);
            faddc(4 + r, me.eps);
        }
        frsqrt(4);
        if (RBK > 1) {
            frsqrt(5);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_MU);
        pack_tile<true>(0, CB_MU, 0);
        pack_tile<true>(4, CB_MU, 1);
        pack_tile<true>(2, CB_MU, 2);
        pack_tile<true>(5, CB_MU, 3);
        tile_regs_release();
    }
    cb_push_back(CB_MU, 4);
    cb_wait_front(CB_MU, N_MU);
    cb_wait_front(CB_EXT, RBK);
}

NOINL void stats_pop() {
    cb_pop_front(CB_MU, N_MU);
    cb_pop_front(CB_EXT, RBK);
}

NOINL void residual_out(bool pop_old) {
    const uint32_t nx = me.nx;
    tile_regs_commit();
    if (pop_old) {
        cb_pop_front(CB_X, RBK * NX_MAX);
    }
    cb_reserve_back(CB_X, RBK * NX_MAX);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_X);
    for (uint32_t r = 0; r < RBK; ++r) {
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(j * RBK + r, CB_X, r * 3 + j);
        }
    }
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t r = 0; r < RBK; ++r) {
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(j * RBK + r, CB_OUT, j * RBK + r);
        }
    }
    tile_regs_release();
    cb_push_back(CB_X, RBK * NX_MAX);
    cb_push_back(CB_OUT, OUT_CAP);

    cb_wait_front(CB_X, RBK * NX_MAX);
    cb_reserve_back(CB_SUM, 4);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RBK; ++r) {
        const uint32_t s = 3 + 2 * r, q = 4 + 2 * r;
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_X, r * 3 + j, j);
        }
        fadd(0, 1, s);
        fmul(0, 0, q);
        fmul(1, 1, 7);
        fadd(q, 7, q);
        if (nx > 2) {
            fadd(s, 2, s);
            fmul(2, 2, 7);
            fadd(q, 7, q);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SUM);
    for (uint32_t i = 0; i < 2 * RBK; ++i) {
        pack_tile<true>(3 + i, CB_SUM, i);
    }
    tile_regs_release();
    cb_push_back(CB_SUM, 4);
    cb_wait_front(CB_SUM, 4);
    cb_reserve_back(CB_STO, 1);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_SUM, CB_CONST);
    for (uint32_t q = 0; q < 2 * RBK; ++q) {
        mm_f<HIFI4>(CB_SUM, CB_CONST, q, C_L0 + q, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_pop_front(CB_SUM, 4);
}

NOINL void add_residual() {
    cb_wait_front(CB_X, RBK * NX_MAX);
    for (uint32_t r = 0; r < RBK; ++r) {
        for (uint32_t j = 0; j < me.nx; ++j) {
            load(CB_X, r * 3 + j, 7);
            fadd(j * RBK + r, 7, j * RBK + r);
        }
    }
}

NOINL void patch_embed(uint32_t ppad) {
    cb_wait_front(CB_PIX, INA_CAP);
    cb_wait_front(CB_PB, 2 * CAM_T);
    tile_regs_acquire();
    mmw_r2(CB_PIX, PE_T, me.nx, 0, RBK, 1);
    for (uint32_t r = 0; r < RBK; ++r) {
        for (uint32_t j = 0; j < me.nx; ++j) {
            load(CB_PB, r * 3 + j, 7);
            fadd(j * RBK + r, 7, j * RBK + r);
        }
    }
    cb_pop_front(CB_PIX, INA_CAP);
    cb_pop_front(CB_PB, 2 * CAM_T);
    residual_out(false);
    skip_w(ppad);
}

NOINL void qkv_unit(uint32_t u) {
    tile_regs_acquire();
#ifndef LV_CAM1
    mm_init_2x2(CB_INX, CB_W, 1);
    for (uint32_t k = 0; k < D_T; ++k) {
        const uint32_t w = ws.next();
        mm_2x2(CB_INX, CB_W, 2 * k, w, 0, 1);
        ws.done2();
    }
    {
        const uint32_t w = ws.next();
        mm_2x2(CB_EXT, CB_W, 0, w, 0, 1);
        ws.done2();
    }
#else
    mmw(CB_INX, D_T, HD_T, 0, RBK, R1(1), 2);
    mmx(CB_EXT, 0, R1(1), HD_T, 2);
#endif
    for (uint32_t r = 0; r < RBK; ++r) {
        load(CB_MU32, MU_RS + r, 4);
        mul_binary_tile_init();
        mul_binary_tile(2 * r, 4, 2 * r);
        mul_binary_tile(2 * r + 1, 4, 2 * r + 1);
    }
    if (u < 2 * NHEAD) {
        for (uint32_t r = 0; r < RBK; ++r) {
            const uint32_t a = 2 * r, b = 2 * r + 1, t = r * 4;
            reconfig_data_format_srca(CB_TAB);
            copy_init(CB_TAB);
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
    }
    tile_regs_commit();
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t i = 0; i < 2 * RBK; ++i) {
        pack_tile<true>(i, CB_OUT, i);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
}

NOINL void qkv() {
    cb_wait_front(CB_INX, RBK * D_T);
    for (uint32_t j = 0; j < me.nh; ++j) {
        qkv_unit(me.h0 + j);
    }
    cb_pop_front(CB_INX, RBK * D_T);
    stats_pop();
}

constexpr uint32_t ATT_CHUNK = 4;
NOINL void att_scores(uint32_t j0, uint32_t n) {
    mm_init_f(CB_AQ, CB_KK, 1);
    for (uint32_t jj = 0; jj < n; ++jj) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f(CB_AQ, CB_KK, d, (j0 + jj) * HD_T + d, jj);
        }
    }
}

NOINL void att_item() {
    cb_wait_front(CB_AQ, HD_T);
    cb_wait_front(CB_KK, CAM_T * HD_T);
    cb_reserve_back(CB_A32, 2 * CAM_T);
    cb_reserve_back(CB_S16, CAM_T);
    tile_regs_acquire();
    att_scores(0, CAM_T);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_A32);
    for (uint32_t j = 0; j < CAM_T; ++j) pack_tile<true>(j, CB_A32, j);
    pack_reconfig_data_format(CB_S16);
    for (uint32_t j = 0; j < CAM_T; ++j) pack_tile<true>(j, CB_S16, j);
    tile_regs_release();
    cb_push_back(CB_A32, 2 * CAM_T);
    cb_push_back(CB_S16, CAM_T);

    cb_wait_front(CB_S16, CAM_T);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_S16, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
    for (uint32_t j = 0; j < CAM_T; ++j) reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, j, C_ONES, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_S16);
    cb_push_back(CB_M, 1);
    cb_pop_front(CB_S16, CAM_T);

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

    cb_wait_front(CB_A32, 2 * CAM_T);
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_AP, 2 * CAM_T);
    for (uint32_t j0 = 0; j0 < CAM_T; j0 += ATT_CHUNK) {
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        reconfig_data_format_srca(CB_A32);
        copy_init(CB_A32);
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) copy_tile(CB_A32, j0 + jj, jj);
        sub_binary_tile_init();
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) sub_binary_tile(jj, 7, jj);
        exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
            exp_tile<false, false, InputClamping::ClampToNegative, 8, false>(jj);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_AP);
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) pack_tile<true>(jj, CB_AP, A32_P + j0 + jj);
        tile_regs_release();
    }
    cb_push_back(CB_AP, 2 * CAM_T);
    cb_pop_front(CB_A32, 2 * CAM_T);
    cb_pop_front(CB_MF, 1);

    cb_wait_front(CB_AP, 2 * CAM_T);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_AP, CB_CONST);
    for (uint32_t j = 0; j < CAM_T; ++j) mm_f<HIFI4>(CB_AP, CB_CONST, A32_P + j, C_ONES, 0);
    cb_wait_front(CB_VV, CAM_T * HD_T);
    mm_init_ct<2>(CB_AP, CB_VV);
    for (uint32_t j = 0; j < CAM_T; ++j) mm_ct<2>(CB_AP, CB_VV, A32_P + j, j * HD_T, 1);
    frecip(0);
    fmul(1, 0, 1);
    fmul(2, 0, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    pack_tile<true>(1, CB_OUT, 0);
    pack_tile<true>(2, CB_OUT, 1);
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_AP, 2 * CAM_T);
    cb_pop_front(CB_AQ, HD_T);
    cb_pop_front(CB_KK, CAM_T * HD_T);
    cb_pop_front(CB_VV, CAM_T * HD_T);
}

NOINL void att() {
    for (uint32_t k = 0; k < me.nit; ++k) att_item();
}

NOINL void proj() {
    cb_wait_front(CB_INA, INA_CAP);
    tile_regs_acquire();
    mmw_r2(CB_INA, D_T, me.nx, 0, 1, D_T);
    mmx_r2(CB_CONST, C_E0, R1(C_E0), me.nx);
    add_residual();
    cb_pop_front(CB_INA, INA_CAP);
    residual_out(true);
}

NOINL void h_begin() {
    MATH((_llk_math_pack_sync_init_<DstSync::SyncHalf, DST_ACCUM_MODE>()));
    PACK((_llk_pack_dest_init_<DstSync::SyncHalf, DST_ACCUM_MODE>()));
}
NOINL void h_end() {
    MATH((_llk_math_pack_sync_init_<DstSync::SyncFull, DST_ACCUM_MODE>()));
    PACK((_llk_pack_dest_init_<DstSync::SyncFull, DST_ACCUM_MODE>()));
    tile_regs_acquire();
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
}
ALWI void h_acquire() { MATH((_llk_math_wait_for_dest_available_<DstSync::SyncHalf>())); }
ALWI void h_commit() { MATH((_llk_math_dest_section_done_<DstSync::SyncHalf, DST_ACCUM_MODE>())); }
ALWI void h_wait() {
    PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_SFPU,
                     ckernel::semaphore::t6_sem(ckernel::semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
}
NOINL void h_release() {
    PACK(({
        TTI_STALLWAIT(p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::PACK | p_stall::WAIT_SFPU);
        ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
        for (uint32_t i = 0; i < 8; ++i) {
            TT_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, i);
        }
        TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::MATH);
        _llk_pack_dest_section_done_<DstSync::SyncHalf, DST_ACCUM_MODE, false>();
    }));
}

NOINL void fc1() {
    cb_wait_front(CB_INX, RBK * D_T);
    h_begin();
    gelu_tanh_tile_init_pack();
    pack_reconfig_data_format(CB_FO);
    for (uint32_t t = 0; t < me.nf; ++t) {
        const uint32_t slot = t % FB;
        h_acquire();
        if (t < 2) {
            load(CB_MU32, MU_RS, 2);
            if (RBK > 1) {
                load(CB_MU32, MU_RS + 1, 3);
            }
#ifndef LV_CAM1
            mm_init_r2<MLP_FID>(CB_INX, CB_W, 1);
#else
            mm_init_f<MLP_FID>(CB_INX, CB_W);
#endif
        }
#ifndef LV_CAM1
        for (uint32_t k = 0; k < D_T; ++k) {
            const uint32_t w = ws.next();
            mm_r2<MLP_FID>(CB_INX, CB_W, 2 * k, w, 0, 1);
            ws.done();
        }
        {
            const uint32_t w = ws.next();
            mm_r2<MLP_FID>(CB_EXT, CB_W, 0, w, 0, 1);
            ws.done();
        }
#else
        for (uint32_t k = 0; k < D_T; ++k) {
            const uint32_t w = ws.next();
            mm_f<MLP_FID>(CB_INX, CB_W, k, w, 0);
            ws.done();
        }
        {
            const uint32_t w = ws.next();
            mm_f<MLP_FID>(CB_EXT, CB_W, 0, w, 0);
            ws.done();
        }
#endif
        h_commit();
        if (slot == 0) {
            cb_reserve_back(CB_FO, FO_CAP);
        }
        h_wait();
        PACK(SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, lv_rgelu, 0, 2, 0, VectorMode::RC));
        if (RBK > 1) {
            PACK(SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, lv_rgelu, 1, 3, 1, VectorMode::RC));
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        pack_tile<true>(0, CB_FO, slot * RBK);
        if (RBK > 1) {
            pack_tile<true>(1, CB_FO, slot * 2 + 1);
        }
        h_release();
        if (slot + 1 == FB || t + 1 == me.nf) {
            cb_push_back(CB_FO, FO_CAP);
        }
    }
    h_end();
    for (uint32_t fb = (me.nf + FB - 1) / FB; fb < FB_BLKS; ++fb) {
        cb_reserve_back(CB_FO, FO_CAP);
        cb_push_back(CB_FO, FO_CAP);
    }
    cb_pop_front(CB_INX, RBK * D_T);
    stats_pop();
}

NOINL void fc2() {
    cb_wait_front(CB_INF, INF_CAP);
    tile_regs_acquire();
    mmw_r2<MLP_FID>(CB_INF, F_T, me.nx, 0, RBK, 1);
    mmx_r2(CB_CONST, C_E0, R1(C_E0), me.nx);
    add_residual();
    cb_pop_front(CB_INF, INF_CAP);
    residual_out(true);
    skip_w(me.bpad);
}

NOINL void mrg_produce(bool deep) {
#ifdef LV_CAM1
    const uint32_t nx = me.nx, h = me.y & 3;
#define LV_SEL(p, i) (C_SEL + (p) * 4 + h)
#else
    const uint32_t nx = me.nx, h = me.y & 1;
#define LV_SEL(p, i) (C_SEL + ((p) * 2 + h) * 2 + (i))
#endif
    cb_wait_front(CB_X, RBK * NX_MAX);
    cb_reserve_back(CB_N, RBK * NX_MAX);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RBK; ++r) {
        load(CB_MU32, deep ? MU_NM + 2 * r : MU_MU + 2 * r, 6);
        load(CB_MU32, deep ? MU_NM + 2 * r + 1 : MU_RS + r, 7);
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < nx; ++j) copy_tile(CB_X, r * 3 + j, r * 3 + j);
        sub_binary_tile_init();
        for (uint32_t j = 0; j < nx; ++j) sub_binary_tile(r * 3 + j, 6, r * 3 + j);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < nx; ++j) mul_binary_tile(r * 3 + j, 7, r * 3 + j);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_N);
    for (uint32_t r = 0; r < RBK; ++r) {
        for (uint32_t j = 0; j < nx; ++j) pack_tile<true>(r * 3 + j, CB_N, r * 3 + j);
    }
    tile_regs_release();
    cb_push_back(CB_N, RBK * NX_MAX);
    cb_wait_front(CB_N, RBK * NX_MAX);
    for (uint32_t s = 0; s < 2; ++s) {
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_CONST, CB_N);
        for (uint32_t pp = 0; pp < 2; ++pp) {
            const uint32_t p = 2 * s + pp;
            for (uint32_t j = 0; j < nx; ++j) {
                for (uint32_t i = 0; i < RBK; ++i) {
                    mm_f<HIFI4>(CB_CONST, CB_N, LV_SEL(p, i), i * 3 + j, pp * 3 + j);
                }
            }
        }
        tile_regs_commit();
        cb_reserve_back(CB_OUT, OUT_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t pp = 0; pp < 2; ++pp) {
            for (uint32_t j = 0; j < nx; ++j) pack_tile<true>(pp * 3 + j, CB_OUT, pp * 3 + j);
        }
        tile_regs_release();
        cb_push_back(CB_OUT, OUT_CAP);
    }
    cb_pop_front(CB_N, RBK * NX_MAX);
#undef LV_SEL
}

NOINL void mrg_compute() {
    cb_wait_front(CB_INA, INA_CAP);
    for (uint32_t fb = 0; fb < me.nf; fb += MFB) {
        const uint32_t nb = me.nf - fb < MFB ? me.nf - fb : MFB;
        tile_regs_acquire();
        mmw1<MLP_FID>(CB_INA, MK_T, nb, 0);
        mmx(CB_CONST, C_E0, NONE, nb, 0);
        fgelu_erf_init();
        for (uint32_t t = 0; t < nb; ++t) fgelu_erf(t);
        tile_regs_commit();
        cb_reserve_back(CB_FO, FO_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_FO);
        for (uint32_t t = 0; t < nb; ++t) pack_tile<true>(t, CB_FO, t);
        tile_regs_release();
        cb_push_back(CB_FO, FO_CAP);
    }
    for (uint32_t fb = (me.nf + MFB - 1) / MFB; fb < MFB_BLKS; ++fb) {
        cb_reserve_back(CB_FO, FO_CAP);
        cb_push_back(CB_FO, FO_CAP);
    }
    cb_pop_front(CB_INA, INA_CAP);

    cb_wait_front(CB_INF, INF_CAP);
    tile_regs_acquire();
    mmw1<MLP_FID>(CB_INF, MK_T, me.nm, MRG_F_OFF);
    mmx(CB_CONST, C_E0, NONE, me.nm, 0);
    tile_regs_commit();
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t j = 0; j < me.nm; ++j) pack_tile<true>(j, CB_OUT, j);
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_INF, INF_CAP);
    skip_w(me.mpad);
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
    me.m0 = get_arg_val<uint32_t>(A_M0);
    me.nm = get_arg_val<uint32_t>(A_NM);
    me.bpad = get_arg_val<uint32_t>(A_BPAD);
    me.mpad = get_arg_val<uint32_t>(A_MPAD);
    me.nit = get_arg_val<uint32_t>(A_NIT);
    for (uint32_t k = 0; k < 3; ++k) me.it[k] = get_arg_val<uint32_t>(A_IT0 + k);
    me.nl = get_common_arg_val<uint32_t>(C_NL);
    me.eps = get_common_arg_val<uint32_t>(C_EPS);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_INX, CB_W, CB_OUT);
    const bool full = me.nl == N_BLOCKS;
    const uint32_t mrg_tiles = get_arg_val<uint32_t>(A_NPM) * PAGE_TILES;

    cb_wait_front(CB_CONST, N_CONST);
    if (me.band()) {
        cb_wait_front(CB_TAB, RBK * 4);
        patch_embed(get_arg_val<uint32_t>(A_NPE) * PAGE_TILES - me.nx * PE_T);
    }
    bool have_stats = false;
    uint32_t d = 0;
    for (uint32_t l = 0; l < me.nl; ++l) {
        if (me.band()) {
            if (!have_stats) stats_in(0);
            qkv();
        }
        att();
        if (me.band()) {
            proj();
            stats_in(0);
            fc1();
            fc2();
            have_stats = false;
            if (full && d < N_MRG && l == (d == 0 ? 5u : d == 1 ? 11u : d == 2 ? 17u : 23u)) {
                const bool deep = d < 3;
                stats_in(deep ? 1 : 0);
                mrg_produce(deep);
                if (me.role & R_MRG) {
                    mrg_compute();
                } else {
                    skip_w(mrg_tiles);
                }
                if (deep) {
                    have_stats = true;
                } else {
                    stats_pop();
                }
            }
        }
        if (full && d < N_MRG && l == (d == 0 ? 5u : d == 1 ? 11u : d == 2 ? 17u : 23u)) {
            ++d;
        }
    }
}
