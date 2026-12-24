// SPDX-License-Identifier: Apache-2.0
//
// LaWAM PREFIX megakernel, TRISC: Qwen3-VL-2B 16-layer LM + final RMSNorm -> h_vlm [S_b, 2048] bf16.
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
#include "mp_defs.hpp"
#if defined(MP_GUPK) && (defined(TRISC_MATH) || defined(TRISC_PACK))
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "ckernel_sfpu_sigmoid.h"
namespace ckernel::sfpu {
inline void mp_swiglu(const std::uint32_t g, const std::uint32_t u, const std::uint32_t r) {
    constexpr std::uint32_t T = 32;
#pragma GCC unroll 1
    for (int d = 0; d < 8; d++) {
        const sfpi::vFloat rr = sfpi::dst_reg[r * T];
        const sfpi::vFloat x = sfpi::dst_reg[g * T] * rr;
        const sfpi::vFloat y = sfpi::dst_reg[u * T] * rr;
        const sfpi::vFloat sx = x * _sfpu_sigmoid_<false>(x);
        sfpi::dst_reg[g * T] = sx * y;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

#define NOINL __attribute__((noinline, noclone))

using namespace mpx;

namespace {

constexpr uint32_t M = get_compile_time_arg_val(CT_M);
constexpr uint32_t C = get_compile_time_arg_val(CT_C);
#ifdef MP_SLIM
constexpr uint32_t S16_CAP = AKV_CAP;
#else
constexpr uint32_t S16_CAP = M_MAX;
#endif

#ifdef MP_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(MP_FID);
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
ALWI void mm_w(uint32_t in0, uint32_t t0, uint32_t t1, uint32_t dst) {
    mm_f<F>(in0, CB_W, t0, t1, dst);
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
NOINL void frsqrt(uint32_t a) {
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Fast>(a);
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
NOINL void mm_stream(uint32_t in0, uint32_t k0, uint32_t k1, uint32_t nj, uint32_t dst0) {
    if (nj == 4) {
        mm_init_ct<4, F>(in0, CB_W);
        for (uint32_t k = k0; k < k1; ++k) {
            const uint32_t w = ws.next();
            mm_ct<4, F>(in0, CB_W, k, w, dst0);
            ws.done_n<4>();
        }
        return;
    }
    if ((nj & 1u) == 0u) {
        mm_init_ct<2, F>(in0, CB_W);
        for (uint32_t k = k0; k < k1; ++k) {
            for (uint32_t j = 0; j < nj; j += 2) {
                const uint32_t w = ws.next();
                mm_ct<2, F>(in0, CB_W, k, w, dst0 + j);
                ws.done_n<2>();
            }
        }
        return;
    }
    mm_init_f<F>(in0, CB_W);
    for (uint32_t k = k0; k < k1; ++k) {
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_w<F>(in0, k, w, dst0 + j);
            ws.done();
        }
    }
}

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, f0, nf, lpad, nit, it[2], nl, dump, v0, nv;
    uint32_t eps, inv_d, inv_hd;
    bool band() const { return role & R_BAND; }
};
Me me;

NOINL void residual_out(bool pop_old) {
    const uint32_t nx = me.nx;
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 7);
    for (uint32_t j = 1; j < nx; ++j) {
        mul_binary_tile_init();
        mul_binary_tile(j, j, 6);
        add_binary_tile_init();
        add_binary_tile(7, 6, 7);
    }
    tile_regs_commit();
    if (pop_old) {
        cb_pop_front(CB_X, NX_MAX);
    }
    cb_reserve_back(CB_X, NX_MAX);
    cb_reserve_back(CB_SQ, 1);
    tile_regs_wait();
    pack_reconfig_data_format(CB_X);
    for (uint32_t j = 0; j < nx; ++j) {
        pack_tile<true>(j, CB_X, j);
    }
    pack_to(7, CB_SQ, 0);
    tile_regs_release();
    cb_push_back(CB_X, NX_MAX);
    cb_push_back(CB_SQ, 1);
    cb_wait_front(CB_SQ, 1);
    cb_wait_front(CB_X, NX_MAX);
    cb_wait_front(CB_G, 8);
    cb_reserve_back(CB_STO, 1);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_SQ, CB_CONST);
    mm_f<HIFI4>(CB_SQ, CB_CONST, 0, C_ONES, 0);
    reconfig_data_format_srca(CB_X);
    copy_init(CB_X);
    for (uint32_t j = 0; j < nx; ++j) {
        copy_tile(CB_X, j, 1 + j);
    }
    for (uint32_t j = 0; j < nx; ++j) {
        reconfig_data_format_srca(CB_G);
        copy_init(CB_G);
        copy_tile(CB_G, j, 7);
        mul_binary_tile_init();
        mul_binary_tile(1 + j, 7, 1 + j);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t j = 0; j < nx; ++j) {
        pack_tile<true>(1 + j, CB_OUT, j);
    }
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_SQ, 1);
    cb_pop_front(CB_G, 8);
}

NOINL void rstd_in() {
    cb_wait_front(CB_STAT, C_MAX);
    cb_reserve_back(CB_RS, 1);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_STAT, CB_CONST);
    for (uint32_t c = 0; c < C; ++c) {
        mm_f<HIFI4>(CB_STAT, CB_CONST, c, C_IDENT, 0);
    }
    fscale(0, me.inv_d);
    faddc(0, me.eps);
    frsqrt(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_RS, 0);
    tile_regs_release();
    cb_push_back(CB_RS, 1);
    cb_pop_front(CB_STAT, C_MAX);
    cb_wait_front(CB_RS, 1);
}

NOINL void add_residual() {
    cb_wait_front(CB_X, NX_MAX);
    for (uint32_t j = 0; j < me.nx; ++j) {
        load(CB_X, j, 7);
        fadd(j, 7, j);
    }
}

NOINL void init_x0() {
    cb_wait_front(CB_DP, D_T);
    tile_regs_acquire();
    mm_init_f(CB_DP, CB_DP);
    for (uint32_t j = 0; j < me.nx; ++j) {
        for (uint32_t m = 0; m < IMG_T; ++m) {
            mm_f(CB_DP, CB_DP, DP_P + m, DP_IMG + m * me.nx + j, j);
        }
    }
    for (uint32_t j = 0; j < me.nx; ++j) {
        load(CB_DP, DP_TEXT + j, 7);
        fadd(j, 7, j);
    }
    cb_pop_front(CB_DP, D_T);
    residual_out(false);
}

NOINL void qkv_head(uint32_t hh) {
    tile_regs_acquire();
    mm_stream(CB_INX, 0, D_T, HD_T, 0);
    load(CB_RS, 0, 4);
    mul_binary_tile_init();
    for (uint32_t c = 0; c < HD_T; ++c) {
        mul_binary_tile(c, 4, c);
    }
    if (hh >= NQH + NKVH) {
        tile_regs_commit();
        cb_reserve_back(CB_OUT, OUT_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t c = 0; c < HD_T; ++c) {
            pack_tile<true>(c, CB_OUT, c);
        }
        tile_regs_release();
        cb_push_back(CB_OUT, OUT_CAP);
        return;
    }
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 4);
    mul_binary_tile(1, 1, 5);
    mul_binary_tile(2, 2, 6);
    mul_binary_tile(3, 3, 7);
    add_binary_tile_init();
    add_binary_tile(4, 5, 4);
    add_binary_tile(4, 6, 4);
    add_binary_tile(4, 7, 4);
    tile_regs_commit();
    cb_reserve_back(CB_ACC, HD_T);
    cb_reserve_back(CB_SQ, 1);
    tile_regs_wait();
    pack_reconfig_data_format(CB_ACC);
    for (uint32_t c = 0; c < HD_T; ++c) {
        pack_tile<true>(c, CB_ACC, c);
    }
    pack_to(4, CB_SQ, 0);
    tile_regs_release();
    cb_push_back(CB_ACC, HD_T);
    cb_push_back(CB_SQ, 1);
    const uint32_t g0 = hh < NQH ? 0 : HD_T;
    cb_wait_front(CB_SQ, 1);
    cb_wait_front(CB_ACC, HD_T);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_SQ, CB_CONST);
    mm_f<HIFI4>(CB_SQ, CB_CONST, 0, C_ONES, 0);
    fscale(0, me.inv_hd);
    faddc(0, me.eps);
    frsqrt(0);
    reconfig_data_format_srca(CB_ACC);
    copy_init(CB_ACC);
    for (uint32_t c = 0; c < HD_T; ++c) {
        copy_tile(CB_ACC, c, 1 + c);
    }
    reconfig_data_format_srca(CB_G);
    copy_init(CB_G);
    copy_tile(CB_G, g0 + 0, 5);
    copy_tile(CB_G, g0 + 1, 6);
    copy_tile(CB_G, g0 + 2, 7);
    mul_binary_tile_init();
    for (uint32_t c = 0; c < HD_T; ++c) {
        mul_binary_tile(1 + c, 0, 1 + c);
    }
    mul_binary_tile(1, 5, 1);
    mul_binary_tile(2, 6, 2);
    mul_binary_tile(3, 7, 3);
    load(CB_G, g0 + 3, 5);
    fmul(4, 5, 4);
    for (uint32_t c = 0; c < 2; ++c) {
        const uint32_t a = 1 + c, b = 3 + c;
        reconfig_data_format_srca(CB_TAB);
        copy_init(CB_TAB);
        copy_tile(CB_TAB, 4 + c, 5);
        copy_tile(CB_TAB, 6 + c, 6);
        copy_tile(CB_TAB, c, 7);
        mul_binary_tile_init();
        mul_binary_tile(b, 5, 5);
        mul_binary_tile(a, 6, 6);
        mul_binary_tile(a, 7, a);
        load(CB_TAB, 2 + c, 7);
        fmul(b, 7, b);
        add_binary_tile_init();
        add_binary_tile(a, 5, a);
        add_binary_tile(b, 6, b);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t c = 0; c < HD_T; ++c) {
        pack_tile<true>(1 + c, CB_OUT, c);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_SQ, 1);
    cb_pop_front(CB_ACC, HD_T);
}

#ifdef MP_QKVB
NOINL void qkv_v() {
    tile_regs_acquire();
    mm_stream(CB_INX, 0, D_T, me.nv, 0);
    load(CB_RS, 0, 4);
    mul_binary_tile_init();
    for (uint32_t c = 0; c < me.nv; ++c) {
        mul_binary_tile(c, 4, c);
    }
    tile_regs_commit();
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t c = 0; c < me.nv; ++c) {
        pack_tile<true>(c, CB_OUT, c);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
}
#endif

NOINL void qkv() {
    rstd_in();
    cb_wait_front(CB_INX, D_T);
#ifdef MP_QKVB
    const bool qk = me.nh > 0;
#else
    const bool qk = me.h0 < NQH + NKVH;
#endif
    if (qk) {
        cb_wait_front(CB_G, 8);
    }
#ifdef MP_KVG
    if (me.nv) {
        qkv_v();
    }
#endif
    for (uint32_t j = 0; j < me.nh; ++j) {
        qkv_head(me.h0 + j);
    }
#if defined(MP_QKVB) && !defined(MP_KVG)
    if (me.nv) {
        qkv_v();
    }
#endif
    cb_pop_front(CB_INX, D_T);
    cb_pop_front(CB_RS, 1);
    if (qk) {
        cb_pop_front(CB_G, 8);
    }
}

NOINL void att_item(uint32_t it) {
    const uint32_t r = it % 16, KT = r + 1;
    cb_wait_front(CB_AKV, AKV_CAP);
    cb_wait_front(CB_KK, KV_TILES);
    cb_reserve_back(CB_A32, A32_CAP);
    cb_reserve_back(CB_S16, S16_CAP);
    for (uint32_t j0 = 0; j0 < KT; j0 += ATT_CHUNK) {
        const uint32_t n = KT - j0 < ATT_CHUNK ? KT - j0 : ATT_CHUNK;
        tile_regs_acquire();
        mm_init_f(CB_AKV, CB_KK, 1);
        for (uint32_t jj = 0; jj < n; ++jj) {
            for (uint32_t d = 0; d < HD_T; ++d) {
                mm_f(CB_AKV, CB_KK, AKV_Q + d, (j0 + jj) * HD_T + d, jj);
            }
        }
        mm_init_f<HIFI4>(CB_CONST, CB_AKV);
        for (uint32_t jj = 0; jj < n; ++jj) {
            mm_f<HIFI4>(CB_CONST, CB_AKV, C_IDENT, AKV_MSK + j0 + jj, jj);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t jj = 0; jj < n; ++jj) {
            pack_to(jj, CB_A32, A32_S + j0 + jj);
            pack_to(jj, CB_S16, j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_A32, A32_CAP);
    cb_push_back(CB_S16, S16_CAP);
    cb_wait_front(CB_S16, S16_CAP);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_S16, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
    for (uint32_t j = 0; j < KT; ++j) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, j, C_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_S16);
    cb_push_back(CB_M, 1);
    cb_pop_front(CB_S16, S16_CAP);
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
    cb_wait_front(CB_A32, A32_CAP);
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_AP, A32_CAP);
    for (uint32_t j0 = 0; j0 < KT; j0 += ATT_CHUNK) {
        const uint32_t n = KT - j0 < ATT_CHUNK ? KT - j0 : ATT_CHUNK;
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        reconfig_data_format_srca(CB_A32);
        copy_init(CB_A32);
        for (uint32_t jj = 0; jj < n; ++jj) {
            copy_tile(CB_A32, A32_S + j0 + jj, jj);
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
        for (uint32_t jj = 0; jj < n; ++jj) {
            pack_to(jj, CB_AP, AP_P + j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_AP, A32_CAP);
    cb_pop_front(CB_A32, A32_CAP);
    cb_pop_front(CB_MF, 1);
    cb_wait_front(CB_AP, A32_CAP);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_AP, CB_CONST);
    for (uint32_t j = 0; j < KT; ++j) {
        mm_f<HIFI4>(CB_AP, CB_CONST, AP_P + j, C_ONES, 0);
    }
    cb_wait_front(CB_VV, KV_TILES);
    mm_init_ct<HD_T>(CB_AP, CB_VV);
    for (uint32_t j = 0; j < KT; ++j) {
        mm_ct<HD_T>(CB_AP, CB_VV, AP_P + j, j * HD_T, 1);
    }
    frecip(0);
    mul_binary_tile_init();
    for (uint32_t d = 0; d < HD_T; ++d) {
        mul_binary_tile(1 + d, 0, 1 + d);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t d = 0; d < HD_T; ++d) {
        pack_tile<true>(1 + d, CB_OUT, d);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_AP, A32_CAP);
    cb_pop_front(CB_AKV, AKV_CAP);
    cb_pop_front(CB_KK, KV_TILES);
    cb_pop_front(CB_VV, KV_TILES);
}

NOINL void att() {
    for (uint32_t k = 0; k < me.nit; ++k) {
        att_item(me.it[k]);
    }
}

NOINL void oproj() {
    cb_wait_front(CB_INA, D_T);
    tile_regs_acquire();
    mm_stream(CB_INA, 0, D_T, me.nx, 0);
    add_residual();
    cb_pop_front(CB_INA, D_T);
    residual_out(true);
}

#ifndef MP_GUPK
NOINL void gateup() {
    rstd_in();
    cb_wait_front(CB_INX, D_T);
    for (uint32_t fb = 0; fb < me.nf; fb += GU_BLK) {
        const uint32_t nb = me.nf - fb < GU_BLK ? me.nf - fb : GU_BLK;
        tile_regs_acquire();
        mm_init_f(CB_INX, CB_W);
        for (uint32_t k = 0; k < D_T; ++k) {
            for (uint32_t t = 0; t < 2 * nb; ++t) {
                const uint32_t w = ws.next();
                mm_w(CB_INX, k, w, t < nb ? t : GU_BLK + t - nb);
                ws.done();
            }
        }
        load(CB_RS, 0, 2 * GU_BLK);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < nb; ++i) {
            mul_binary_tile(i, 2 * GU_BLK, i);
            mul_binary_tile(GU_BLK + i, 2 * GU_BLK, GU_BLK + i);
        }
        silu_tile_init();
        for (uint32_t i = 0; i < nb; ++i) {
            silu_tile(i);
        }
        mul_binary_tile_init();
        for (uint32_t i = 0; i < nb; ++i) {
            mul_binary_tile(i, GU_BLK + i, i);
        }
        tile_regs_commit();
        cb_reserve_back(CB_FO, GU_BLK);
        tile_regs_wait();
        pack_reconfig_data_format(CB_FO);
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile<true>(i, CB_FO, i);
        }
        tile_regs_release();
        cb_push_back(CB_FO, GU_BLK);
    }
    for (uint32_t fb = (me.nf + GU_BLK - 1) / GU_BLK; fb < GU_BLKS; ++fb) {
        cb_reserve_back(CB_FO, GU_BLK);
        cb_push_back(CB_FO, GU_BLK);
    }
    cb_pop_front(CB_INX, D_T);
    cb_pop_front(CB_RS, 1);
}
#else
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

NOINL void gateup() {
    rstd_in();
    cb_wait_front(CB_INX, D_T);
    h_begin();
    silu_tile_init_pack();
    pack_reconfig_data_format(CB_FO);
    for (uint32_t t = 0; t < me.nf; ++t) {
        const uint32_t slot = t % GU_BLK;
        h_acquire();
        if (t < 2) {
            load(CB_RS, 0, 2);
            mm_init_ct<2, MLP_FID>(CB_INX, CB_W);
        }
        for (uint32_t k = 0; k < D_T; ++k) {
            const uint32_t w = ws.next();
            mm_ct<2, MLP_FID>(CB_INX, CB_W, k, w, 0);
            ws.done_n<2>();
        }
        h_commit();
        if (slot == 0) {
            cb_reserve_back(CB_FO, GU_BLK);
        }
        h_wait();
        PACK(SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mp_swiglu, 0, 1, 2, VectorMode::RC));
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        pack_tile<true>(0, CB_FO, slot);
        h_release();
        if (slot + 1 == GU_BLK || t + 1 == me.nf) {
            cb_push_back(CB_FO, GU_BLK);
        }
    }
    h_end();
    for (uint32_t fb = (me.nf + GU_BLK - 1) / GU_BLK; fb < GU_BLKS; ++fb) {
        cb_reserve_back(CB_FO, GU_BLK);
        cb_push_back(CB_FO, GU_BLK);
    }
    cb_pop_front(CB_INX, D_T);
    cb_pop_front(CB_RS, 1);
}
#endif

NOINL void downproj(uint32_t l, bool last_run, bool full) {
    const uint32_t b = me.y;
    cb_wait_front(CB_INF, INF_CAP);
    tile_regs_acquire();
    mm_stream<MLP_FID>(CB_INF, 0, F_T, me.nx, 0);
    if (l < N_DEEP && b < IMG_BANDS) {
        cb_wait_front(CB_DP, D_T);
        mm_init_f(CB_DP, CB_DP);
        for (uint32_t j = 0; j < me.nx; ++j) {
            for (uint32_t m = 0; m < IMG_T; ++m) {
                mm_f(CB_DP, CB_DP, DP_P + m, DP_IMG + m * me.nx + j, j);
            }
        }
        cb_pop_front(CB_DP, D_T);
    }
    add_residual();
    cb_pop_front(CB_INF, INF_CAP);
    if (!last_run) {
        residual_out(true);
        return;
    }
    const uint32_t nx = me.nx;
    if (full) {
        // Compute sum of squares from DST[0..nx-1] and save fp32 x to CB_X
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 7);
        for (uint32_t j = 1; j < nx; ++j) {
            mul_binary_tile_init();
            mul_binary_tile(j, j, 6);
            add_binary_tile_init();
            add_binary_tile(7, 6, 7);
        }
        tile_regs_commit();
        cb_pop_front(CB_X, NX_MAX);
        cb_reserve_back(CB_X, NX_MAX);
        cb_reserve_back(CB_SQ, 1);
        tile_regs_wait();
        pack_reconfig_data_format(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(j, CB_X, j);
        }
        pack_to(7, CB_SQ, 0);
        tile_regs_release();
        cb_push_back(CB_X, NX_MAX);
        cb_push_back(CB_SQ, 1);

        // Row sum of squares -> CB_STO
        cb_wait_front(CB_SQ, 1);
        cb_reserve_back(CB_STO, 1);
        tile_regs_acquire();
        mm_init_f(CB_SQ, CB_CONST);
        mm_f(CB_SQ, CB_CONST, 0, C_ONES, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_STO, 0);
        tile_regs_release();
        cb_push_back(CB_STO, 1);
        cb_pop_front(CB_SQ, 1);

        // All-gather row rstd, then full fp32 RMSNorm: x * gamma_final * rstd -> CB_OUT (bf16)
        rstd_in();
        cb_wait_front(CB_X, NX_MAX);
        cb_wait_front(CB_G, 8);
        cb_reserve_back(CB_OUT, OUT_CAP);
        tile_regs_acquire();
        load(CB_RS, 0, 6);
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_X, j, j);
        }
        for (uint32_t j = 0; j < nx; ++j) {
            load(CB_G, j, 7);
            fmul(j, 7, j);
            fmul(j, 6, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(j, CB_OUT, j);
        }
        tile_regs_release();
        cb_push_back(CB_OUT, OUT_CAP);
        cb_pop_front(CB_RS, 1);
        cb_pop_front(CB_G, 8);
        cb_pop_front(CB_X, NX_MAX);
        return;
    }
    tile_regs_commit();
    if (me.dump) {
        cb_reserve_back(CB_O32, NX_MAX);
    }
    tile_regs_wait();
    if (me.dump) {
        pack_reconfig_data_format(CB_O32);
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(j, CB_O32, j);
        }
    }
    tile_regs_release();
    if (me.dump) {
        cb_push_back(CB_O32, NX_MAX);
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
    me.lpad = get_arg_val<uint32_t>(A_LPAD);
    me.nit = get_arg_val<uint32_t>(A_NIT);
    me.it[0] = get_arg_val<uint32_t>(A_IT0);
    me.it[1] = get_arg_val<uint32_t>(A_IT1);
    me.v0 = get_arg_val<uint32_t>(A_V0);
    me.nv = get_arg_val<uint32_t>(A_NV);
    me.nl = get_common_arg_val<uint32_t>(C_NL);
    me.dump = get_common_arg_val<uint32_t>(C_DUMP);
    me.eps = get_common_arg_val<uint32_t>(C_EPS);
    me.inv_d = get_common_arg_val<uint32_t>(C_INV_D);
    me.inv_hd = get_common_arg_val<uint32_t>(C_INV_HD);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_INX, CB_W, CB_OUT);
    const bool full = me.nl == N_LAYERS;
    cb_wait_front(CB_CONST, N_CONST);
    if (me.band()) {
        cb_wait_front(CB_TAB, 8);
        init_x0();
    }
    for (uint32_t l = 0; l < me.nl; ++l) {
        if (me.band()) {
            qkv();
        }
        att();
        if (me.band()) {
            oproj();
            gateup();
            downproj(l, l + 1 == me.nl, full);
            skip_w(me.lpad);
        }
    }
}
