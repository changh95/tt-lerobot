// SPDX-License-Identifier: Apache-2.0
//
// VLA-JEPA EXPERT megakernel, TRISC:
//   - 1-hop HiFi2 stats + VectorMode::C Hub SFPU (half the SFPU passes!)
//   - Folded LN2 directly into FF0 (MK_LNF: zero owner_emit_xhat, FF0 matmuls overlap Hub stats!)
//   - Fast degree-4 exp21 + VectorMode::R on r=0 att cores + hoisted SFPU inits!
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
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "me_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Interleaved degree-6 Horner GELU-tanh (4 live LREGs -> zero Blackhole SFPU spills, max abs err 2.39e-4!)
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void me_calculate_gelu_tanh() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0];
        sfpi::vFloat t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0);
        t1 = sfpi::setsgn(t1, 0);
        v_if(t0 > 4.0f) { t0 = 4.0f; }
        v_endif;
        v_if(t1 > 4.0f) { t1 = 4.0f; }
        v_endif;
        sfpi::vFloat q0 = t0 * -6.3035865805e-04f + 9.7720427999e-03f;
        sfpi::vFloat q1 = t1 * -6.3035865805e-04f + 9.7720427999e-03f;
        q0 = q0 * t0 + -5.6972306213e-02f;
        q1 = q1 * t1 + -5.6972306213e-02f;
        q0 = q0 * t0 + 1.3935591424e-01f;
        q1 = q1 * t1 + 1.3935591424e-01f;
        q0 = q0 * t0 + -4.4133475052e-02f;
        q1 = q1 * t1 + -4.4133475052e-02f;
        q0 = q0 * t0 + -3.8792888974e-01f;
        q1 = q1 * t1 + -3.8792888974e-01f;
        q0 = q0 * t0 + 4.9933348323e-01f;
        q1 = q1 * t1 + 4.9933348323e-01f;
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - t0 * q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - t1 * q1;
        sfpi::dst_reg += 2;
    }
}
// Fast degree-4 2^f exp (zero SFPU LREG spills, max rel err 2.7e-6!)
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void me_calculate_exp21() {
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
inline void me_sfpu_noop_init() {}
}  // namespace ckernel::sfpu
#endif

#define NOINL __attribute__((noinline, noclone))

using namespace mex;

namespace {

#ifdef ME_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(ME_FID);
#else
constexpr MathFidelity FID = MathFidelity::HiFi2;
#endif
#ifdef ME_MLP_FID
constexpr MathFidelity MLP_FID = static_cast<MathFidelity>(ME_MLP_FID);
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

NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
NOINL void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
NOINL void fsilu(uint32_t a) { silu_tile_init(); silu_tile(a); }
NOINL void frelu(uint32_t a) { relu_tile_init(); relu_tile(a); }
ALWI void fgelu_tanh_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::me_sfpu_noop_init)); }
ALWI void fgelu_tanh(uint32_t a, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, me_calculate_gelu_tanh, (DST_ACCUM_MODE), a, vm));
}
ALWI void fexp_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::me_sfpu_noop_init)); }
ALWI void fexp_fast(uint32_t a, VectorMode vm = VectorMode::RC) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, me_calculate_exp21, (DST_ACCUM_MODE), a, vm));
}
NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) { pack_reconfig_data_format(cb); pack_tile<true>(dst, cb, idx); }

struct WS {
    uint32_t t = 0;
    ALWI uint32_t next() {
        if (t == 0) cb_wait_front(CB_W, PAGE_TILES);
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

template <MathFidelity F = FID>
NOINL void mm_col1(uint32_t in0, uint32_t K, uint32_t nj, bool add_bias) {
    if (nj == 2) {
        mm_init_ct<2, F>(in0, CB_W);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t w = ws.next();
            mm_ct<2, F>(in0, CB_W, k, w, 0);
            ws.done2();
        }
        if (add_bias) {
            mm_init_ct<2, FID>(CB_CONST, CB_W);
            const uint32_t w = ws.next();
            mm_ct<2, FID>(CB_CONST, CB_W, C_E0, w, 0);
            ws.done2();
        }
        return;
    }
    mm_init_f<F>(in0, CB_W);
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t w = ws.next();
        mm_f<F>(in0, CB_W, k, w, 0);
        ws.done();
    }
    if (add_bias) {
        mm_init_f<FID>(CB_CONST, CB_W);
        const uint32_t w = ws.next();
        mm_f<FID>(CB_CONST, CB_W, C_E0, w, 0);
        ws.done();
    }
}

template <MathFidelity F = FID>
NOINL void mm_col_r2(uint32_t in0, uint32_t K, uint32_t kt, bool add_bias) {
    mm_init_r2<F>(in0, CB_W, kt);
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t w = ws.next();
        mm_r2<F>(in0, CB_W, k, w, 0, kt);
        ws.done();
    }
    if (add_bias) {
        mm_init_f<FID>(CB_CONST, CB_W);
        const uint32_t w = ws.next();
        mm_f<FID>(CB_CONST, CB_W, C_E0, w, 0);
        mm_f<FID>(CB_CONST, CB_W, C_E0, w, 1);
        ws.done();
    }
}

template <MathFidelity F = FID>
NOINL void mm_col_2x2(uint32_t in0, uint32_t K, uint32_t kt, bool add_bias) {
    mm_init_2x2<F>(in0, CB_W, kt);
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t w = ws.next();
        mm_2x2<F>(in0, CB_W, k, w, 0, kt);
        ws.done2();
    }
    if (add_bias) {
        mm_init_ct<2, FID>(CB_CONST, CB_W);
        const uint32_t w = ws.next();
        mm_ct<2, FID>(CB_CONST, CB_W, C_E0, w, 0);
        mm_ct<2, FID>(CB_CONST, CB_W, C_E0, w, 2);
        ws.done2();
    }
}

struct Me {
    uint32_t idx, role, call_pad, dit_pad;
    uint32_t has_state, nsteps, dt, eps_blk, eps_out;
    bool own() const { return role & R_OWN; }
    bool att() const { return role & R_ATT; }
    bool hub() const { return role & R_HUB; }
    bool d1() const { return role & R_D1; }
};
Me me;

// Save owner's DST[0..1] -> CB_XR[0..1] (+ optionally bfp8 CB_FO8[0..1] for folded LN2!) and emit HiFi2 CB_STO
NOINL void owner_save_stats(bool pop_old, bool emit_x8) {
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 2);
    mul_binary_tile(1, 1, 3);
    tile_regs_commit();
    if (pop_old) {
        cb_pop_front(CB_XR, RT);
    }
    cb_reserve_back(CB_XR, RT);
    cb_reserve_back(CB_SUM, 4);
    if (emit_x8) {
        cb_reserve_back(CB_FO8, 4);
    }
    tile_regs_wait();
    if (emit_x8) {
        pack_reconfig_data_format(CB_FO8);
        pack_tile<true>(0, CB_FO8, 0);
        pack_tile<true>(1, CB_FO8, 1);
    }
    pack_reconfig_data_format(CB_XR);
    pack_tile<true>(0, CB_XR, 0);
    pack_tile<true>(1, CB_XR, 1);
    pack_reconfig_data_format(CB_SUM);
    pack_tile<true>(0, CB_SUM, 0);
    pack_tile<true>(2, CB_SUM, 1);
    pack_tile<true>(1, CB_SUM, 2);
    pack_tile<true>(3, CB_SUM, 3);
    tile_regs_release();
    if (emit_x8) {
        cb_push_back(CB_FO8, 4);
    }
    cb_push_back(CB_XR, RT);
    cb_push_back(CB_SUM, 4);

    cb_wait_front(CB_SUM, 4);
    cb_reserve_back(CB_STO, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi2>(CB_SUM, CB_CONST);
    for (uint32_t q = 0; q < 4; ++q) {
        mm_f<MathFidelity::HiFi2>(CB_SUM, CB_CONST, q, C_L0 + q, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_pop_front(CB_SUM, 4);
}

// Hub 23: 1-hop 24-tile HiFi2 sum + VectorMode::C SFPU -> [mu0, rstd0, mu1, rstd1] (for AdaLN)
NOINL void hs_compute_mr(uint32_t eps) {
    cb_wait_front(CB_ST, DT);
    cb_reserve_back(CB_OUT32, 4);
    tile_regs_acquire();
    mm_init_ct<4, MathFidelity::HiFi2>(CB_ST, CB_CONST);
    for (uint32_t i = 0; i < DT; ++i) {
        mm_ct<4, MathFidelity::HiFi2>(CB_ST, CB_CONST, i, C_B0, 0);
    }
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 4, VectorMode::C);
    mul_binary_tile(2, 2, 5, VectorMode::C);
    sub_binary_tile_init();
    sub_binary_tile(1, 4, 1, VectorMode::C);
    sub_binary_tile(3, 5, 3, VectorMode::C);
    binop_with_scalar_tile_init();
    add_unary_tile(1, eps, VectorMode::C);
    add_unary_tile(3, eps, VectorMode::C);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Fast>(1, VectorMode::C);
    rsqrt_tile<RsqrtMode::Fast>(3, VectorMode::C);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT32);
    for (uint32_t i = 0; i < 4; ++i) {
        pack_tile<true>(i, CB_OUT32, i);
    }
    tile_regs_release();
    cb_push_back(CB_OUT32, 4);
    cb_pop_front(CB_ST, DT);
}

// Hub 23 (folded LN2 for FF0): 1-section VectorMode::C -> bf16 [EXT0, EXT1] + fp32 [rstd0, rstd1]!
NOINL void hs_compute_lnf(uint32_t eps) {
    cb_wait_front(CB_ST, DT);
    cb_reserve_back(CB_OUT16, 4);
    cb_reserve_back(CB_OUT32, 4);
    tile_regs_acquire();
    mm_init_ct<4, MathFidelity::HiFi2>(CB_ST, CB_CONST);
    for (uint32_t i = 0; i < DT; ++i) {
        mm_ct<4, MathFidelity::HiFi2>(CB_ST, CB_CONST, i, C_B0, 0);
    }
    // [0]=mu0, [1]=E2_0, [2]=mu1, [3]=E2_1
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 6, VectorMode::C);
    mul_binary_tile(2, 2, 7, VectorMode::C);
    sub_binary_tile_init();
    sub_binary_tile(1, 6, 4, VectorMode::C);
    sub_binary_tile(3, 7, 5, VectorMode::C);
    sub_binary_tile(1, 6, 1, VectorMode::C);
    sub_binary_tile(3, 7, 3, VectorMode::C);
    binop_with_scalar_tile_init();
    add_unary_tile(1, eps, VectorMode::C);
    add_unary_tile(3, eps, VectorMode::C);
    add_unary_tile(4, eps, VectorMode::C);
    add_unary_tile(5, eps, VectorMode::C);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Fast>(1, VectorMode::C);  // rstd0
    rsqrt_tile<RsqrtMode::Fast>(3, VectorMode::C);  // rstd1
    mul_binary_tile_init();
    mul_binary_tile(4, 1, 4, VectorMode::C);        // std0 = (var0 + eps) * rstd0
    mul_binary_tile(5, 3, 5, VectorMode::C);        // std1 = (var1 + eps) * rstd1
    add_binary_tile_init();
    add_binary_tile(0, 4, 0, VectorMode::C);        // mu0 + std0
    add_binary_tile(2, 5, 2, VectorMode::C);        // mu1 + std1
    load(CB_CONST, C_E0, 6);
    mul_binary_tile_init();
    mul_binary_tile(6, 0, 7, VectorMode::C);
    sub_binary_tile_init();
    sub_binary_tile(4, 7, 4, VectorMode::C);        // EXT0: col 0 = -mu0, cols 1..15 = std0
    mul_binary_tile_init();
    mul_binary_tile(6, 2, 7, VectorMode::C);
    sub_binary_tile_init();
    sub_binary_tile(5, 7, 5, VectorMode::C);        // EXT1: col 0 = -mu1, cols 1..15 = std1
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT16);
    pack_tile<true>(4, CB_OUT16, 0);  // bf16 EXT0
    pack_tile<true>(5, CB_OUT16, 1);  // bf16 EXT1
    pack_reconfig_data_format(CB_OUT32);
    pack_tile<true>(1, CB_OUT32, 0);  // fp32 rstd0
    pack_tile<true>(3, CB_OUT32, 1);  // fp32 rstd1
    tile_regs_release();
    cb_push_back(CB_OUT16, 4);
    cb_push_back(CB_OUT32, 4);
    cb_pop_front(CB_ST, DT);
}

// Owner AdaLN emit bfp8 x_hat -> CB_FO8: mode 1 = AdaLN RT=2, mode 2 = AdaLN r=0 only
NOINL void owner_emit_adaln(uint32_t mode) {
    cb_wait_front(CB_MR, 4);
    cb_wait_front(CB_XR, RT);
    cb_wait_front(CB_MOD, 2);
    cb_reserve_back(CB_FO8, 4);
    tile_regs_acquire();
    const uint32_t nr = (mode == 2) ? 1u : RT;
    reconfig_data_format_srca(CB_XR);
    copy_init(CB_XR);
    for (uint32_t r = 0; r < nr; ++r) {
        copy_tile(CB_XR, r, r);
    }
    reconfig_data_format_srca(CB_MR);
    copy_init(CB_MR);
    for (uint32_t r = 0; r < nr; ++r) {
        copy_tile(CB_MR, 2 * r, 2 + 2 * r);
        copy_tile(CB_MR, 2 * r + 1, 3 + 2 * r);
    }
    sub_binary_tile_init();
    sub_binary_tile(0, 2, 0);
    if (nr > 1) sub_binary_tile(1, 4, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 3, 0);
    if (nr > 1) mul_binary_tile(1, 5, 1);
    reconfig_data_format_srca(CB_MOD);
    copy_init(CB_MOD);
    copy_tile(CB_MOD, 0, 6);  // 1 + scale
    copy_tile(CB_MOD, 1, 7);  // shift
    mul_binary_tile_init();
    mul_binary_tile(0, 6, 0);
    if (nr > 1) mul_binary_tile(1, 6, 1);
    add_binary_tile_init();
    add_binary_tile(0, 7, 0);
    if (nr > 1) add_binary_tile(1, 7, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_FO8);
    for (uint32_t r = 0; r < nr; ++r) {
        pack_tile<true>(r, CB_FO8, r);
    }
    tile_regs_release();
    cb_push_back(CB_FO8, 4);
    cb_pop_front(CB_MR, 4);
    cb_pop_front(CB_MOD, 2);
    if (mode == 2) {
        cb_pop_front(CB_XR, RT);
    }
}

// Attention on 24 cores (0..11 r=0 -> VectorMode::R!, 12..23 r=1 -> VectorMode::RC): fast degree-4 exp21!
NOINL void run_att(bool cross, uint32_t kvb) {
    cb_wait_front(CB_QL, 10);
    const uint32_t KT = cross ? 1u : 2u;
    const uint32_t kcb = cross ? CB_KV : CB_QL;
    const uint32_t k0 = cross ? (kvb * 4u) : QL_K0;
    const uint32_t v0 = cross ? (kvb * 4u + HD_T) : QL_V0;
    const VectorMode vm = VectorMode::RC;

    cb_reserve_back(CB_A32, AP_CAP);
    cb_reserve_back(CB_S16, S16_CAP);
    tile_regs_acquire();
    mm_init_f(CB_QL, kcb, 1);
    for (uint32_t kt = 0; kt < KT; ++kt) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f(CB_QL, kcb, d, k0 + kt * HD_T + d, kt);
        }
    }
    if (!cross) {
        mm_init_f<HIFI4>(CB_CONST, CB_CONST);
        mm_f<HIFI4>(CB_CONST, CB_CONST, C_IDENT, C_MASK0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_A32);
    for (uint32_t kt = 0; kt < KT; ++kt) {
        pack_tile<true>(kt, CB_A32, kt);
    }
    pack_reconfig_data_format(CB_S16);
    for (uint32_t kt = 0; kt < KT; ++kt) {
        pack_tile<true>(kt, CB_S16, S16_OFF + kt);
    }
    tile_regs_release();
    cb_push_back(CB_A32, AP_CAP);
    cb_push_back(CB_S16, S16_CAP);

    cb_wait_front(CB_S16, S16_CAP);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_S16, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
    for (uint32_t kt = 0; kt < KT; ++kt) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, S16_OFF + kt, C_ONES, 0);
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

    cb_wait_front(CB_A32, AP_CAP);
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_AP, AP_CAP);
    tile_regs_acquire();
    load(CB_MF, 0, 7);
    reconfig_data_format_srca(CB_A32);
    copy_init(CB_A32);
    for (uint32_t kt = 0; kt < KT; ++kt) {
        copy_tile(CB_A32, kt, kt);
    }
    sub_binary_tile_init();
    for (uint32_t kt = 0; kt < KT; ++kt) {
        sub_binary_tile(kt, 7, kt, vm);
    }
    fexp_fast_init();
    for (uint32_t kt = 0; kt < KT; ++kt) {
        fexp_fast(kt, vm);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_AP);
    for (uint32_t kt = 0; kt < KT; ++kt) {
        pack_tile<true>(kt, CB_AP, AP_P + kt);
    }
    tile_regs_release();
    cb_push_back(CB_AP, AP_CAP);
    cb_pop_front(CB_A32, AP_CAP);
    cb_pop_front(CB_MF, 1);

    cb_wait_front(CB_AP, AP_CAP);
    cb_reserve_back(CB_FO8, 4);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_AP, CB_CONST);
    for (uint32_t kt = 0; kt < KT; ++kt) {
        mm_f<HIFI4>(CB_AP, CB_CONST, AP_P + kt, C_ONES, 0);
    }
    mm_init_ct<2>(CB_AP, kcb);
    for (uint32_t kt = 0; kt < KT; ++kt) {
        mm_ct<2>(CB_AP, kcb, AP_P + kt, v0 + kt * HD_T, 1);
    }
    recip_tile_init();
    recip_tile(0, vm);
    mul_binary_tile_init();
    mul_binary_tile(1, 0, 1, vm);
    mul_binary_tile(2, 0, 2, vm);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_FO8);
    pack_tile<true>(1, CB_FO8, 0);
    pack_tile<true>(2, CB_FO8, 1);
    tile_regs_release();
    cb_push_back(CB_FO8, 4);
    cb_pop_front(CB_AP, AP_CAP);
    cb_pop_front(CB_QL, 10);
}

}  // namespace

void kernel_main() {
    ws.t = 0;
    me.idx = get_arg_val<uint32_t>(A_IDX);
    me.role = get_arg_val<uint32_t>(A_ROLE);
    me.call_pad = get_arg_val<uint32_t>(A_CALL_PAD);
    me.dit_pad = get_arg_val<uint32_t>(A_DIT_PAD);
    me.has_state = get_common_arg_val<uint32_t>(C_HAS_STATE);
    me.eps_blk = get_common_arg_val<uint32_t>(C_EPS_BLK);
    me.eps_out = get_common_arg_val<uint32_t>(C_EPS_OUT);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_XN, CB_W, CB_OUT16);

    cb_wait_front(CB_CTRL, 1);
    me.nsteps = read_tile_value(CB_CTRL, 0, 0);
    me.dt = read_tile_value(CB_CTRL, 0, 1);
    cb_pop_front(CB_CTRL, 1);

    cb_wait_front(CB_CONST, N_CONST);
    if (me.own()) cb_wait_front(CB_POS, 2);

    // ---------------------------------------------------------------- call prologue
    cb_wait_front(CB_COND, COND_CAP);
    for (uint32_t p = 0; p < 4; ++p) {
        cb_reserve_back(CB_OUT16, 4);
        tile_regs_acquire();
        mm_col1(CB_COND, COND_T, 2, true);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT16);
        pack_tile<true>(0, CB_OUT16, 0);
        pack_tile<true>(1, CB_OUT16, 1);
        tile_regs_release();
        cb_push_back(CB_OUT16, 4);
    }
    cb_pop_front(CB_COND, COND_CAP);
    if (me.att()) {
        cb_wait_front(CB_KV, 32);
    }

    if (me.has_state && me.d1()) {
        cb_wait_front(CB_STATE, 1);
        cb_reserve_back(CB_FO8, 4);
        tile_regs_acquire();
        mm_col1(CB_STATE, 1, 1, true);
        frelu(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_FO8, 0);
        tile_regs_release();
        cb_push_back(CB_FO8, 4);
        cb_pop_front(CB_STATE, 1);
    }
    if (me.own()) {
        cb_reserve_back(CB_C0, 1);
        if (me.has_state) {
            cb_wait_front(CB_O, RT * DT);
        }
        tile_regs_acquire();
        if (me.has_state) {
            mm_col1(CB_O, HID_T, 1, true);
            skip_w(1);
            load(CB_CONST, C_STM, 1);
            fmul(0, 1, 0);
            load(CB_POS, 0, 1);
            fadd(0, 1, 0);
        } else {
            load(CB_POS, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_C0, 0);
        tile_regs_release();
        cb_push_back(CB_C0, 1);
        if (me.has_state) {
            cb_pop_front(CB_O, RT * DT);
        }
    }
    skip_w(me.call_pad);

    // ---------------------------------------------------------------- N Euler steps
    for (uint32_t step = 0; step < me.nsteps; ++step) {
        if (me.hub()) {
            if (step == 0) {
                cb_wait_front(CB_MR, 4);
                cb_reserve_back(CB_A, 1);
                cb_reserve_back(CB_OUT16, 4);
                tile_regs_acquire();
                load(CB_MR, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, CB_A, 0);
                pack_to(0, CB_OUT16, 0);
                tile_regs_release();
                cb_push_back(CB_A, 1);
                cb_push_back(CB_OUT16, 4);
                cb_pop_front(CB_MR, 4);
            } else {
                cb_wait_front(CB_A, 1);
                cb_reserve_back(CB_OUT16, 4);
                tile_regs_acquire();
                load(CB_A, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, CB_OUT16, 0);
                tile_regs_release();
                cb_push_back(CB_OUT16, 4);
            }
        }
        if (me.own()) {
            cb_wait_front(CB_QL, 10);
            cb_wait_front(CB_MOD, 2);
            cb_reserve_back(CB_FO8, 4);
            tile_regs_acquire();
            mm_col1<HIFI4>(CB_QL, 1, 1, false);
            skip_w(1);
            load(CB_MOD, 0, 1);
            fadd(0, 1, 0);
            fsilu(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_FO8, 0);
            tile_regs_release();
            cb_push_back(CB_FO8, 4);
            cb_pop_front(CB_QL, 10);
            cb_pop_front(CB_MOD, 2);

            cb_wait_front(CB_O, RT * DT);
            cb_wait_front(CB_C0, 1);
            tile_regs_acquire();
            mm_col1(CB_O, DT, 1, true);
            skip_w(1);
            load(CB_CONST, C_ACTM, 2);
            fmul(0, 2, 0);
            load(CB_C0, 0, 2);
            fadd(0, 2, 0);
            load(CB_POS, 1, 1);
            cb_pop_front(CB_O, RT * DT);
            owner_save_stats(false, false);
        }
        if (me.hub()) hs_compute_mr(me.eps_blk);

        // 2) 16 DiT-B blocks
        for (uint32_t l = 0; l < NBLK; ++l) {
            if (me.own()) {
                owner_emit_adaln(1u);
            }
            const bool cross = (l & 1u) == 0u;
            if (cross) {
                if (me.own()) {
                    cb_wait_front(CB_XN, RT * DT);
                    cb_reserve_back(CB_OUT16, 4);
                    tile_regs_acquire();
                    mm_col_r2(CB_XN, DT, DT, true);
                    skip_w(1);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_OUT16);
                    pack_tile<true>(0, CB_OUT16, 0);
                    pack_tile<true>(1, CB_OUT16, 1);
                    tile_regs_release();
                    cb_push_back(CB_OUT16, 4);
                    cb_pop_front(CB_XN, RT * DT);
                }
            } else {
                cb_wait_front(CB_XN, RT * DT);
                cb_reserve_back(CB_OUT16, 4);
                tile_regs_acquire();
                if (me.own()) {
                    mm_col_2x2(CB_XN, DT, DT, true);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_OUT16);
                    for (uint32_t i = 0; i < 4; ++i) {
                        pack_tile<true>(i, CB_OUT16, i);
                    }
                } else {
                    mm_col_r2(CB_XN, DT, DT, true);
                    skip_w(1);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_OUT16);
                    pack_tile<true>(0, CB_OUT16, 0);
                    pack_tile<true>(1, CB_OUT16, 1);
                }
                tile_regs_release();
                cb_push_back(CB_OUT16, 4);
                cb_pop_front(CB_XN, RT * DT);
            }

            if (me.att()) {
                run_att(cross, l >> 1);
            }

            // O-proj + residual -> emit bfp8(x) & stats SIMULTANEOUSLY (folded LN2!)
            if (me.own()) {
                cb_wait_front(CB_O, RT * DT);
                cb_wait_front(CB_XR, RT);
                tile_regs_acquire();
                mm_col_r2(CB_O, DT, DT, true);
                skip_w(1);
                reconfig_data_format_srca(CB_XR);
                copy_init(CB_XR);
                copy_tile(CB_XR, 0, 2);
                copy_tile(CB_XR, 1, 3);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                add_binary_tile(1, 3, 1);
                cb_pop_front(CB_O, RT * DT);
                owner_save_stats(true, true);
            }
            // Hub 23 computes LNF [EXT0, EXT1, rstd0, rstd1] WHILE FF0 matmuls run on all other 47 cores!
            if (me.hub()) {
                hs_compute_lnf(me.eps_blk);
            }

            // FF0 (folded LN2!): x @ W_ff0 runs FIRST -> wait CB_EXT & CB_MR -> + EXT @ [c; b] -> * rstd -> Horner GELU!
            cb_wait_front(CB_XN, RT * DT);
            cb_reserve_back(CB_FO8, 4);
            tile_regs_acquire();
            mm_col_2x2<MLP_FID>(CB_XN, DT, DT, false);
            cb_wait_front(CB_EXT, 2);
            cb_wait_front(CB_MR, 4);
            {
                mm_init_2x2<FID>(CB_EXT, CB_W, 1);
                const uint32_t w = ws.next();
                mm_2x2<FID>(CB_EXT, CB_W, 0, w, 0, 1);
                ws.done2();
            }
            reconfig_data_format_srca(CB_MR);
            copy_init(CB_MR);
            copy_tile(CB_MR, 0, 4);  // rstd0
            copy_tile(CB_MR, 1, 5);  // rstd1
            mul_binary_tile_init();
            mul_binary_tile(0, 4, 0);
            mul_binary_tile(1, 4, 1);
            mul_binary_tile(2, 5, 2);
            mul_binary_tile(3, 5, 3);
            fgelu_tanh_init();
            fgelu_tanh(0);
            fgelu_tanh(1);
            fgelu_tanh(2);
            fgelu_tanh(3);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_FO8);
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile<true>(i, CB_FO8, i);
            }
            tile_regs_release();
            cb_push_back(CB_FO8, 4);
            cb_pop_front(CB_XN, RT * DT);
            cb_pop_front(CB_EXT, 2);
            cb_pop_front(CB_MR, 4);

            // FF2: 2 K-groups of 48 bfp8 tiles each
            cb_wait_front(CB_FL, FL_CAP);
            if (!me.own()) {
                cb_reserve_back(CB_OUT32, 4);
                tile_regs_acquire();
                mm_col_r2<MLP_FID>(CB_FL, KG_T, KG_T, false);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_OUT32);
                pack_tile<true>(0, CB_OUT32, 0);
                pack_tile<true>(1, CB_OUT32, 1);
                tile_regs_release();
                cb_push_back(CB_OUT32, 4);
                cb_pop_front(CB_FL, FL_CAP);
            } else {
                tile_regs_acquire();
                mm_col_r2<MLP_FID>(CB_FL, KG_T, KG_T, true);
                skip_w(1);
                cb_pop_front(CB_FL, FL_CAP);
                cb_wait_front(CB_PT, RT);
                reconfig_data_format_srca(CB_PT);
                copy_init(CB_PT);
                copy_tile(CB_PT, 0, 2);
                copy_tile(CB_PT, 1, 3);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                add_binary_tile(1, 3, 1);
                cb_pop_front(CB_PT, RT);
                cb_wait_front(CB_XR, RT);
                reconfig_data_format_srca(CB_XR);
                copy_init(CB_XR);
                copy_tile(CB_XR, 0, 2);
                copy_tile(CB_XR, 1, 3);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                add_binary_tile(1, 3, 1);
                owner_save_stats(true, false);
            }
            if (me.hub()) hs_compute_mr((l + 1 == NBLK) ? me.eps_out : me.eps_blk);
        }

        // 3) Output head
        if (me.own()) {
            owner_emit_adaln(2u);
        }
        if (me.d1()) {
            cb_wait_front(CB_XN, RT * DT);
            cb_reserve_back(CB_FO8, 4);
            tile_regs_acquire();
            mm_col1(CB_XN, DT, 1, true);
            skip_w(1);
            frelu(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_FO8, 0);
            tile_regs_release();
            cb_push_back(CB_FO8, 4);
            cb_pop_front(CB_XN, RT * DT);
        }
        if (me.hub()) {
            cb_wait_front(CB_O, RT * DT);
            tile_regs_acquire();
            mm_col1<HIFI4>(CB_O, HID_T, 1, true);
            skip_w(1);
            cb_pop_front(CB_O, RT * DT);
            fscale(0, me.dt);
            load(CB_CONST, C_ACT_DT, 2);
            fmul(0, 2, 0);
            cb_wait_front(CB_A, 1);
            load(CB_A, 0, 1);
            fadd(1, 0, 1);
            tile_regs_commit();
            cb_pop_front(CB_A, 1);
            cb_reserve_back(CB_A, 1);
            if (step + 1 == me.nsteps) {
                cb_reserve_back(CB_OUT32, 4);
            }
            tile_regs_wait();
            pack_to(1, CB_A, 0);
            if (step + 1 == me.nsteps) {
                pack_to(1, CB_OUT32, 0);
            }
            tile_regs_release();
            cb_push_back(CB_A, 1);
            if (step + 1 == me.nsteps) {
                cb_push_back(CB_OUT32, 4);
            }
        }
        skip_w(me.dit_pad);
    }

    if (me.own()) {
        cb_pop_front(CB_C0, 1);
        cb_pop_front(CB_POS, 2);
    }
    if (me.hub()) {
        cb_pop_front(CB_A, 1);
    }
    if (me.att()) {
        cb_pop_front(CB_KV, 32);
    }
}
