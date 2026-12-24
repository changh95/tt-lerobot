// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0 expert megakernel, TRISC: optimized 18L Gemma-300M denoising loop:
//   - Distributed 32-Owner bfp8 W_at2 + boot-once hoisted state_proj(state)
//   - All compute-core weights (qkv, o_proj, up|gate, down, W_at2) in bfp8 CB_W8
//   - ROW_MOP=true + k_steps on ALL matmuls & attention Q@K^T (in1 column stride) + P@V
//   - Fast interleaved SFPI Horner GELU (4e-5), branchless SiLU (1.3e-5), fast rsqrt (<1e-6)
//   - FPU ELWADD owner_reduce + FPU mul_acc attention merge + preloaded fp32 residuals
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
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "mk_defs.hpp"
#ifdef MK_TRACE
#include "api/debug/dprint.h"
#define TR(tag, v)                                      \
    do {                                                \
        DPRINT_UNPACK("U " tag " {}\n", (uint32_t)(v)); \
        DPRINT_MATH("M " tag " {}\n", (uint32_t)(v));   \
        DPRINT_PACK("P " tag " {}\n", (uint32_t)(v));   \
    } while (0)
#else
#define TR(tag, v) \
    do {           \
    } while (0)
#endif

#define NOINL __attribute__((noinline, noclone))

#ifdef TRISC_MATH
namespace ckernel::sfpu {

inline void mk_sfpu_noop_init() {}

template <uint32_t B0, uint32_t B1, uint32_t B2>
inline void mk_load_prgm3() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, (B0 >> 16) & 0xFFFFu, B0 & 0xFFFFu);
    _sfpu_load_config32_(p_sfpu::LREG13, (B1 >> 16) & 0xFFFFu, B1 & 0xFFFFu);
    _sfpu_load_config32_(p_sfpu::LREG14, (B2 >> 16) & 0xFFFFu, B2 & 0xFFFFu);
}

// Interleaved degree-9 minimax Horner GELU-tanh (max abs error 4.0e-5 in fp32, ~7x faster than stock gelu_tanh_tile)
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void mk_gelu_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0];
        sfpi::vFloat t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0);
        t1 = sfpi::setsgn(t1, 0);
        v_if(t0 > 4.25f) { t0 = 4.25f; }
        v_endif;
        v_if(t1 > 4.25f) { t1 = 4.25f; }
        v_endif;
        sfpi::vFloat q0 = t0 * -1.432145018e-05f + 3.306026920e-04f;
        sfpi::vFloat q1 = t1 * -1.432145018e-05f + 3.306026920e-04f;
        q0 = q0 * t0 + -3.156597493e-03f;
        q1 = q1 * t1 + -3.156597493e-03f;
        q0 = q0 * t0 + 1.561119035e-02f;
        q1 = q1 * t1 + 1.561119035e-02f;
        q0 = q0 * t0 + -3.921917826e-02f;
        q1 = q1 * t1 + -3.921917826e-02f;
        q0 = q0 * t0 + 3.103299625e-02f;
        q1 = q1 * t1 + 3.103299625e-02f;
        q0 = q0 * t0 + 4.830191657e-02f;
        q1 = q1 * t1 + 4.830191657e-02f;
        q0 = q0 * t0 + 5.249063484e-03f;
        q1 = q1 * t1 + 5.249063484e-03f;
        q0 = q0 * t0 + -3.992681503e-01f;
        q1 = q1 * t1 + -3.992681503e-01f;
        q0 = q0 * t0 + 4.999349117e-01f;
        q1 = q1 * t1 + 4.999349117e-01f;
        q0 = t0 * q0;
        q1 = t1 * q1;
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - q1;
        sfpi::dst_reg += 2;
    }
}

// Fast branchless SFPI SiLU: silu(x) = relu(x) - |x| * e / (1 + e), max abs err 1.3e-5, zero recip!
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void mk_silu_fast() {
    sfpi::vFloat c0 = EXP_21F_BF16_C0;
    sfpi::vFloat c1 = EXP_21F_BF16_C1;
    sfpi::vFloat c2 = EXP_21F_BF16_C2;
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat t = sfpi::setsgn(x, 0);
        sfpi::vFloat nt = sfpi::setsgn(x, 1);  // -|x| <= 0
        sfpi::vFloat e = _sfpu_exp_21f_bf16_<true>(nt, c0, c1, c2);
        sfpi::vFloat q = e * -1.109016687e-01f + 4.340958893e-01f;
        q = q * e + -7.848469615e-01f;
        q = q * e + 9.585866332e-01f;
        q = q * e + -9.969338775e-01f;
        q = q * e + 9.999624491e-01f;
        sfpi::dst_reg[0] = (x + t) * 0.5f - (t * e) * q;
        sfpi::dst_reg++;
    }
}

// Fast 2-row interleaved reciprocal for positive finite denominators (SFPARECIP + 1 Newton = 14-bit exact, ~6x faster)
inline void mk_recip_fast_init() {
    _init_sfpu_config_reg();
    _sfpu_load_config32_(p_sfpu::LREG12, 0x4000u, 0x0000u);  // 2.0f
}
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void mk_recip_fast() {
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

// Fast 2-row interleaved rsqrt (<1e-6 rel err, ~5x faster than rsqrt_tile)
inline void mk_rsqrt_fast_init() { mk_load_prgm3<0x5f3759dfu, 0x3fc00000u, 0xbf000000u>(); }
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void mk_rsqrt_fast() {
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

}  // namespace ckernel::sfpu
#endif

using namespace mk;

namespace {

constexpr uint32_t RT = get_compile_time_arg_val(CT_RT);
constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t CHT = get_compile_time_arg_val(CT_CHT);
#ifdef MK_RT1_MM
constexpr uint32_t RTM = 1;
#else
constexpr uint32_t RTM = RT;
#endif
constexpr uint32_t SPASS = 7;
constexpr uint32_t NCH = get_compile_time_arg_val(CT_NCH);
constexpr bool ROWLOOP = NCH * RT > GRID_ROWS;
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(CT_EPS_BITS);
constexpr uint32_t IN0_PAGES = 64 * RT;
constexpr uint32_t X_TILES = 32 * RT;

#if defined(MK_FID)
constexpr MathFidelity LOFI = static_cast<MathFidelity>(MK_FID);
constexpr MathFidelity HIFI2 = static_cast<MathFidelity>(MK_FID);
#else
#ifdef MK_FID8_HIFI2
constexpr MathFidelity LOFI = MathFidelity::HiFi2;
#else
constexpr MathFidelity LOFI = MathFidelity::LoFi;
#endif
#ifdef MK_FID2
constexpr MathFidelity HIFI2 = static_cast<MathFidelity>(MK_FID2);
#else
constexpr MathFidelity HIFI2 = MathFidelity::HiFi2;
#endif
#endif
constexpr MathFidelity HIFI4 = MathFidelity::HiFi4;

#ifdef MK_QKV_FID
constexpr MathFidelity QKV_FID = static_cast<MathFidelity>(MK_QKV_FID);
#else
constexpr MathFidelity QKV_FID = LOFI;
#endif
#ifdef MK_O_FID
constexpr MathFidelity O_FID = static_cast<MathFidelity>(MK_O_FID);
#else
constexpr MathFidelity O_FID = HIFI2;
#endif
#ifdef MK_UG_FID
constexpr MathFidelity UG_FID = static_cast<MathFidelity>(MK_UG_FID);
#else
constexpr MathFidelity UG_FID = LOFI;
#endif
#ifdef MK_DOWN_FID
constexpr MathFidelity DOWN_FID = static_cast<MathFidelity>(MK_DOWN_FID);
#else
constexpr MathFidelity DOWN_FID = HIFI2;
#endif
#ifdef MK_ATT_FID
constexpr MathFidelity ATT_FID_E = static_cast<MathFidelity>(MK_ATT_FID);
#else
constexpr MathFidelity ATT_FID_E = HIFI2;
#endif
#ifdef MK_AT2_FID
constexpr MathFidelity AT2_FID = static_cast<MathFidelity>(MK_AT2_FID);
#else
constexpr MathFidelity AT2_FID = HIFI2;
#endif

// ---------------------------------------------------------------- LLK wrappers (also reused by kernels_p2/pe_trisc.hpp)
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
ALWI void mul_acc_init(uint32_t icb0, uint32_t icb1) {
    reconfig_data_format(icb0, icb1);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, HIFI4>(icb0, icb1, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(icb0, icb1)));
}
ALWI void mul_acc(uint32_t icb0, uint32_t icb1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB(icb0, icb1, t0, t1)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          HIFI4,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, dst, false)));
}
ALWI void mul_acc2_init(uint32_t icb0, uint32_t icb1) {
    reconfig_data_format(icb0, icb1);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(icb0, icb1, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(icb0, icb1)));
}
ALWI void mul_acc2(uint32_t icb0, uint32_t icb1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB(icb0, icb1, t0, t1)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, dst, false)));
}
ALWI void add_acc_init(uint32_t icb0, uint32_t icb1) {
    reconfig_data_format(icb0, icb1);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::LoFi>(icb0, icb1, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(icb0, icb1)));
}
ALWI void add_acc(uint32_t icb0, uint32_t icb1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB(icb0, icb1, t0, t1)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, dst, false)));
}

#ifdef MK_SFPLUT_GELU
ALWI void fast_gelu_init() { gelu_tile_init<true>(); }
ALWI void fast_gelu(uint32_t idst) { gelu_tile<true>(idst); }
#else
ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::mk_sfpu_noop_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mk_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
#endif
#ifdef MK_FAST_EXP
constexpr bool MK_EXP_APPROX = true;
#else
constexpr bool MK_EXP_APPROX = false;
#endif
ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::mk_sfpu_noop_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mk_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::mk_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mk_recip_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::mk_rsqrt_fast_init)); }
ALWI void fast_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mk_rsqrt_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}

// ---------------------------------------------------------------- small DST helpers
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
NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
NOINL void fexp(uint32_t a) {
    exp_tile_init<false>();
    exp_tile<false>(a);
}
NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
NOINL void fma3(uint32_t a, uint32_t b, uint32_t c) {
    fmul(a, b, a);
    fadd(a, c, a);
}
NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct Me {
    uint32_t bits, kind, head, ur, kc, npre, kt0, n;
    bool has(uint32_t b) const { return (bits & b) != 0; }
};
Me me;
uint32_t g_dt_bits = 0;

// ================================================================ pair: qkv + RMS r scale + RoPE (1 acquire, ROW_MOP ct=2, rt=RT, k_steps=4)
NOINL void pair_qkv() {
    TR("pair_qkv", 0);
    cb_wait_front(CB_IN0, IN0_PAGES);
    cb_reserve_back(CB_QKVO, 2 * RT);
    tile_regs_acquire();
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<QKV_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, RTM)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, RTM, 32)));
    for (uint32_t pg = 0; pg < 8; ++pg) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t k = 0; k < 4; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, pg * 4 + k, 2 * k, 2, RTM, 32);
            }
        }));
        MATH((llk_math_matmul<QKV_FID, MM_THROTTLE, true>(0, 2, RTM, 4)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
    cb_wait_front(CB_RTOK, 1);
    reconfig_data_format_srca(CB_IN0);
    copy_init(CB_IN0);
    for (uint32_t r = 0; r < RT; ++r) {
        copy_tile(CB_IN0, X_TILES + r, 4 + r);
    }
    mul_binary_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        mul_binary_tile(2 * r, 4 + r, 2 * r);
        mul_binary_tile(2 * r + 1, 4 + r, 2 * r + 1);
    }
    if (me.kind != PK_V) {
        // DST[2*r] = x0, DST[2*r+1] = x1; temps DST[4], DST[5]
        reconfig_data_format_srca(CB_TAB);
        copy_init(CB_TAB);
        for (uint32_t r = 0; r < RT; ++r) {
            const uint32_t a = 2 * r, b = 2 * r + 1;
            copy_tile(CB_TAB, 4 * r + 2, 4);  // sin j (signed)
            fmul(b, 4, 4);                    // x1 * sin0
            copy_tile(CB_TAB, 4 * r + 1, 5);  // cos j+4
            fmul(b, 5, b);                    // x1 * cos1
            copy_tile(CB_TAB, 4 * r + 3, 5);  // sin j+4 (signed)
            fmul(a, 5, 5);                    // x0 * sin1
            fadd(b, 5, b);                    // out1 = x1*cos1 + x0*sin1
            copy_tile(CB_TAB, 4 * r + 0, 5);  // cos j
            fmul(a, 5, a);                    // x0 * cos0
            fadd(a, 4, a);                    // out0 = x0*cos0 + x1*sin0
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_QKVO);
    for (uint32_t i = 0; i < 2 * RT; ++i) {
        pack_tile<true>(i, CB_QKVO, i);
    }
    tile_regs_release();
    cb_push_back(CB_QKVO, 2 * RT);
    cb_pop_front(CB_IN0, IN0_PAGES);
    cb_pop_front(CB_RTOK, 1);
}

// ================================================================ owner: boot-once state_proj + distributed W_at2
NOINL void owner_init_state() {
    cb_wait_front(CB_TAB, 4);  // [state_in, W_state[n], b_state[n], b_at2[n]]
    cb_reserve_back(CB_QKVO, 2);
    tile_regs_acquire();
    load(CB_TAB, 2, 0);  // b_state[n]
    mm_init_f<HIFI4>(CB_TAB, CB_TAB);
    mm_f<HIFI4>(CB_TAB, CB_TAB, 0, 1, 0);  // state_in @ W_state[n] + b_state[n]
    load(CB_CONST, CONST_MROW0, 2);
    fmul(0, 2, 0);       // DST[0] = M_ROW0 * state_proj(state)[n]
    load(CB_TAB, 3, 1);  // DST[1] = b_at2[n]
    tile_regs_commit();
    cb_pop_front(CB_TAB, 4);
    tile_regs_wait();
    pack_reconfig_data_format(CB_QKVO);
    pack_tile<true>(0, CB_QKVO, 0);
    pack_tile<true>(1, CB_QKVO, 1);
    tile_regs_release();
    cb_push_back(CB_QKVO, 2);
    cb_wait_front(CB_QKVO, 2);  // resident for all steps!
}

NOINL void owner_inproj(bool has_res) {
    TR("owner_inproj", 0);
    cb_wait_front(CB_IN0, IN0_PAGES);  // h_at [RT, 32]
    tile_regs_acquire();
    reconfig_data_format_srca(CB_QKVO);
    copy_init(CB_QKVO);
    for (uint32_t r = 0; r < RT; ++r) {
        copy_tile(CB_QKVO, 1, r);  // preload b_at2[n]
    }
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<AT2_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 1, RTM)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 1, RTM, 32)));
    for (uint32_t kb = 0; kb < 4; ++kb) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t k = 0; k < 8; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, kb * 8 + k, k, 1, RTM, 32);
            }
        }));
        MATH((llk_math_matmul<AT2_FID, MM_THROTTLE, true>(0, 1, RTM, 8)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
    // Row 0: M_ROWS1 * (h_at[0] @ W_at2 + b_at2) + x_state[n]
    load(CB_CONST, CONST_MROWS1, 2);
    fmul(0, 2, 0);
    load(CB_QKVO, 0, 3);
    fadd(0, 3, 0);
    tile_regs_commit();
    if (has_res) {
        cb_pop_front(CB_XRES, RT);
    }
    cb_reserve_back(CB_XRES, RT);
    cb_reserve_back(CB_XS, RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XRES, r);
    }
    pack_reconfig_data_format(CB_XS);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XS, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_push_back(CB_XS, RT);
    cb_pop_front(CB_IN0, IN0_PAGES);
}

// ================================================================ unit: one key chunk (2D causal state/action mask)
NOINL void scores_block(uint32_t i0, uint32_t n, uint32_t mask_base) {
    const uint32_t t_end = me.kt0 + i0 + n;
    const uint32_t t_start = me.kt0 + i0;
    const uint32_t n_pre = (t_start < PT) ? ((t_end <= PT) ? n : (PT - t_start)) : 0u;
    const uint32_t n_suf = n - n_pre;
    if (n_pre > 0) {
        reconfig_data_format(CB_KV, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID_E, MM_THROTTLE, true>(CB_Q, CB_KV, 1, n_pre, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, n_pre, 1, DH_T)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_KV, DH_T)));
        UNPACK(({
            for (uint32_t d = 0; d < DH_T; ++d) {
                llk_unpack_AB_matmul(CB_Q, CB_KV, me.ur * DH_T + d, i0 * DH_T + d, n_pre, 1, DH_T);
            }
        }));
        MATH((llk_math_matmul<ATT_FID_E, MM_THROTTLE, true>(0, n_pre, 1, DH_T)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_KV, 1)));
    }
    if (n_suf > 0) {
        const uint32_t s0 = (t_start + n_pre) - PT;
        reconfig_data_format(CB_KSV, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID_E, MM_THROTTLE, true>(CB_Q, CB_KSV, 1, n_suf, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KSV, 1, n_suf, 1, DH_T)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_KSV, DH_T)));
        UNPACK(({
            for (uint32_t d = 0; d < DH_T; ++d) {
                llk_unpack_AB_matmul(CB_Q, CB_KSV, me.ur * DH_T + d, s0 * DH_T + d, n_suf, 1, DH_T);
            }
        }));
        MATH((llk_math_matmul<ATT_FID_E, MM_THROTTLE, true>(n_pre, n_suf, 1, DH_T)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_KSV, 1)));
    }
    // Add 2D causal mask via fast FPU LoFi IDENT @ MASK (exact for bf16!)
    mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_MASK);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::LoFi>(CB_CONST, CB_MASK, CONST_IDENT, mask_base + i, i);
    }
}

NOINL void pv_block() {
    const uint32_t n_pre = me.npre;
    const uint32_t n_suf = CHT - n_pre;
    if (n_pre > 0) {
        reconfig_data_format(CB_KV, CB_S);
        MATH((llk_math_matmul_init<ATT_FID_E, MM_THROTTLE, true>(CB_S, CB_KV, 0, DH_T, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_S, CB_KV, 0, DH_T, 1, CHT)));
        UNPACK(({
            for (uint32_t i = 0; i < n_pre; ++i) {
                llk_unpack_AB_matmul(CB_S, CB_KV, i, (CHT + i) * DH_T, DH_T, 1, CHT);
            }
        }));
        MATH((llk_math_matmul<ATT_FID_E, MM_THROTTLE, true>(0, DH_T, 1, n_pre)));
    }
    if (n_suf > 0) {
        const uint32_t s0 = (me.kt0 + n_pre) - PT;
        reconfig_data_format(CB_KSV, CB_S);
        MATH((llk_math_matmul_init<ATT_FID_E, MM_THROTTLE, true>(CB_S, CB_KSV, 0, DH_T, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_S, CB_KSV, 0, DH_T, 1, CHT)));
        UNPACK(({
            for (uint32_t i = 0; i < n_suf; ++i) {
                llk_unpack_AB_matmul(CB_S, CB_KSV, n_pre + i, DH_T * RT + (s0 + i) * DH_T, DH_T, 1, CHT);
            }
        }));
        MATH((llk_math_matmul<ATT_FID_E, MM_THROTTLE, true>(0, DH_T, 1, n_suf)));
    }
}

NOINL void unit_row_common(uint32_t mask_row_off) {
    cb_reserve_back(CB_S, CHT);
    if constexpr (CHT <= SPASS) {
        tile_regs_acquire();
        scores_block(0, CHT, mask_row_off);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_S);
        for (uint32_t i = 0; i < CHT; ++i) {
            pack_tile<true>(i, CB_S, i);
        }
        tile_regs_release();
    } else {
        for (uint32_t i0 = 0; i0 < CHT; i0 += SPASS) {
            const uint32_t n = CHT - i0 < SPASS ? CHT - i0 : SPASS;
            tile_regs_acquire();
            scores_block(i0, n, mask_row_off + i0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_S);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile<true>(i, CB_S, i0 + i);
            }
            tile_regs_release();
        }
    }
    cb_push_back(CB_S, CHT);
    cb_wait_front(CB_S, CHT);
    reconfig_data_format(CB_S, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < CHT; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S, CB_CONST, i, CONST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_S);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);
    reconfig_data_format(CB_CONST, CB_M);
    mul_bcast_cols_init(CB_CONST, CB_M);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mul_tiles_bcast_cols(CB_CONST, CB_M, CONST_ONES, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);
    reconfig_data_format(CB_S, CB_M);
    sub_bcast_cols_init(CB_S, CB_M);
    exp_tile_init<MK_EXP_APPROX>();
    if constexpr (CHT <= SPASS) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < CHT; ++i) {
            sub_tiles_bcast_cols(CB_S, CB_M, i, 0, i);
            exp_tile<MK_EXP_APPROX>(i);
        }
        tile_regs_commit();
        cb_pop_front(CB_S, CHT);
        cb_reserve_back(CB_S, CHT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_S);
        for (uint32_t i = 0; i < CHT; ++i) {
            pack_tile<true>(i, CB_S, i);
        }
        tile_regs_release();
        cb_push_back(CB_S, CHT);
    } else {
        for (uint32_t i0 = 0; i0 < CHT; i0 += SPASS) {
            const uint32_t n = CHT - i0 < SPASS ? CHT - i0 : SPASS;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                sub_tiles_bcast_cols(CB_S, CB_M, i, 0, i);
                exp_tile<MK_EXP_APPROX>(i);
            }
            tile_regs_commit();
            cb_pop_front(CB_S, n);
            cb_reserve_back(CB_S, n);
            tile_regs_wait();
            pack_reconfig_data_format(CB_S);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile<true>(i, CB_S, i);
            }
            tile_regs_release();
            cb_push_back(CB_S, n);
        }
    }
    cb_wait_front(CB_S, CHT);
    cb_reserve_back(CB_L, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_S);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_S, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_S, CB_CONST, 0, 1, 1, CHT)));
    UNPACK(({
        for (uint32_t i = 0; i < CHT; ++i) {
            llk_unpack_AB_matmul(CB_S, CB_CONST, i, CONST_ONES, 1, 1, CHT);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, CHT)));
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_L, 0);
    tile_regs_release();
    cb_push_back(CB_L, 1);
    cb_reserve_back(CB_OP, DH_T);
    tile_regs_acquire();
    pv_block();
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OP);
    for (uint32_t d = 0; d < DH_T; ++d) {
        pack_tile<true>(d, CB_OP, d);
    }
    tile_regs_release();
    cb_push_back(CB_OP, DH_T);
    cb_pop_front(CB_S, CHT);
    cb_pop_front(CB_M, 1);
}

NOINL void unit_attention() {
    TR("unit_attention", 0);
    cb_wait_front(CB_Q, DH_T * RT);
    if (me.npre) {
        cb_wait_front(CB_KV, 2 * CHT * DH_T);
    }
    if (me.has(R_LASTCH)) {
        cb_wait_front(CB_KSV, 2 * DH_T * RT);
    }
    unit_row_common(0);
    cb_pop_front(CB_Q, DH_T * RT);
    if (me.npre) {
        cb_pop_front(CB_KV, 2 * CHT * DH_T);
    }
    if (me.has(R_LASTCH)) {
        cb_pop_front(CB_KSV, 2 * DH_T * RT);
    }
}

// ================================================================ merger (fast FPU mul_acc, zero HiFi4 diag matmul!)
NOINL void merge() {
    TR("merge", 0);
    constexpr uint32_t NP = NCH;
    cb_wait_front(CB_PART, DH_T * (NCH - 1));
    cb_wait_front(CB_PM, NCH - 1);
    cb_wait_front(CB_PL, NCH - 1);
    cb_wait_front(CB_OP, DH_T);
    cb_wait_front(CB_MF, 1);
    cb_wait_front(CB_L, 1);
    cb_reserve_back(CB_D, NP);
    tile_regs_acquire();
    load(CB_MF, 0, 0);
    reconfig_data_format_srca(CB_PM);
    copy_init(CB_PM);
    binary_max_tile_init();
    for (uint32_t i = 1; i < NP; ++i) {
        copy_tile(CB_PM, i - 1, 1);
        binary_max_tile(0, 1, 0);
    }
    load(CB_MF, 0, 1);
    reconfig_data_format_srca(CB_PM);
    copy_init(CB_PM);
    for (uint32_t i = 1; i < NP; ++i) {
        copy_tile(CB_PM, i - 1, 1 + i);
    }
    sub_binary_tile_init();
    for (uint32_t i = 0; i < NP; ++i) {
        sub_binary_tile(1 + i, 0, 1 + i);
    }
    exp_tile_init<MK_EXP_APPROX>();
    for (uint32_t i = 0; i < NP; ++i) {
        exp_tile<MK_EXP_APPROX>(1 + i);
    }
    load(CB_L, 0, 0);
    fmul(0, 1, 0);
    reconfig_data_format_srca(CB_PL);
    copy_init(CB_PL);
    for (uint32_t i = 1; i < NP; ++i) {
        copy_tile(CB_PL, i - 1, 7);
        fmul(7, 1 + i, 7);
        fadd(0, 7, 0);
    }
    fast_recip_init();
    fast_recip(0);
    mul_binary_tile_init();
    for (uint32_t i = 0; i < NP; ++i) {
        mul_binary_tile(1 + i, 0, 1 + i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    for (uint32_t i = 0; i < NP; ++i) {
        pack_tile<true>(1 + i, CB_D, i);
    }
    tile_regs_release();
    cb_push_back(CB_D, NP);
    cb_wait_front(CB_D, NP);
    cb_reserve_back(CB_CTXO, DH_T);
    tile_regs_acquire();
    // CB_D[i] has row weight broadcast across all 32 cols -> elementwise mul_acc is 8x faster than HiFi4 matmul!
    mul_acc2_init(CB_D, CB_OP);
    for (uint32_t d = 0; d < DH_T; ++d) {
        mul_acc2(CB_D, CB_OP, 0, d, d);
    }
    mul_acc2_init(CB_D, CB_PART);
    for (uint32_t i = 1; i < NP; ++i) {
        for (uint32_t d = 0; d < DH_T; ++d) {
            mul_acc2(CB_D, CB_PART, i, (i - 1) * DH_T + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_CTXO);
    for (uint32_t d = 0; d < DH_T; ++d) {
        pack_tile<true>(d, CB_CTXO, d);
    }
    tile_regs_release();
    cb_push_back(CB_CTXO, DH_T);
    cb_pop_front(CB_D, NP);
    cb_pop_front(CB_PART, DH_T * (NCH - 1));
    cb_pop_front(CB_PM, NCH - 1);
    cb_pop_front(CB_PL, NCH - 1);
    cb_pop_front(CB_OP, DH_T);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_L, 1);
}

NOINL void unit_attention_rl() {
    cb_wait_front(CB_Q, DH_T * RT);
    if (me.npre) {
        cb_wait_front(CB_KV, 2 * CHT * DH_T);
    }
    if (me.has(R_LASTCH)) {
        cb_wait_front(CB_KSV, 2 * DH_T * RT);
    }
    for (uint32_t r = 0; r < RT; ++r) {
        me.ur = r;
        unit_row_common(r * CHT);
        if (me.has(R_MERGER)) {
            merge();
        }
    }
    cb_pop_front(CB_Q, DH_T * RT);
    if (me.npre) {
        cb_pop_front(CB_KV, 2 * CHT * DH_T);
    }
    if (me.has(R_LASTCH)) {
        cb_pop_front(CB_KSV, 2 * DH_T * RT);
    }
}

// ================================================================ owner residual pack (CB_XRES already preloaded!)
NOINL void owner_pack_res() {
    tile_regs_commit();
    cb_pop_front(CB_XRES, RT);
    cb_reserve_back(CB_XRES, RT);
    cb_reserve_back(CB_XS, RT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XRES, r);
    }
    pack_reconfig_data_format(CB_XS);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XS, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_push_back(CB_XS, RT);
}

NOINL void owner_oproj() {
    TR("owner_oproj", 0);
    cb_wait_front(CB_IN0, IN0_PAGES);
    cb_wait_front(CB_XRES, RT);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_XRES);
    copy_init(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        copy_tile(CB_XRES, r, r);
    }
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<O_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 1, RTM)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 1, RTM, 64)));
    for (uint32_t kb = 0; kb < 8; ++kb) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t k = 0; k < 8; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, kb * 8 + k, k, 1, RTM, 64);
            }
        }));
        MATH((llk_math_matmul<O_FID, MM_THROTTLE, true>(0, 1, RTM, 8)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
    owner_pack_res();
    cb_pop_front(CB_IN0, IN0_PAGES);
}

NOINL void owner_reduce() {
    TR("owner_reduce", 0);
    cb_wait_front(CB_RED, 8 * RT);
    cb_wait_front(CB_XRES, RT);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_XRES);
    copy_init(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        copy_tile(CB_XRES, r, r);
    }
    add_acc_init(CB_RED, CB_RED);
    for (uint32_t p = 0; p < 4; ++p) {
        for (uint32_t r = 0; r < RT; ++r) {
            add_acc(CB_RED, CB_RED, (2 * p) * RT + r, (2 * p + 1) * RT + r, r);
        }
    }
    owner_pack_res();
    cb_pop_front(CB_RED, 8 * RT);
}

// ================================================================ MLP: up|gate (ROW_MOP ct=2, rt=RT, k_steps=4 + fast GELU)
NOINL void mlp_upgate() {
    TR("mlp_upgate", 0);
    cb_wait_front(CB_IN0, IN0_PAGES);
    cb_reserve_back(CB_H, 2 * RT);
    constexpr uint32_t RB = 2 * RT;
    for (uint32_t jj = 0; jj < 2; ++jj) {
        tile_regs_acquire();
        reconfig_data_format(CB_W8, CB_IN0);
        MATH((llk_math_matmul_init<UG_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, RTM)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, RTM, 32)));
        for (uint32_t pg = 0; pg < 8; ++pg) {
            cb_wait_front(CB_W8, PAGE_TILES);
            UNPACK(({
                for (uint32_t k = 0; k < 4; ++k) {
                    llk_unpack_AB_matmul(CB_IN0, CB_W8, pg * 4 + k, 2 * k, 2, RTM, 32);
                }
            }));
            MATH((llk_math_matmul<UG_FID, MM_THROTTLE, true>(0, 2, RTM, 4)));
            cb_pop_front(CB_W8, PAGE_TILES);
        }
        if (jj == 0) {
            cb_wait_front(CB_RTOK, 1);
        }
        reconfig_data_format_srca(CB_IN0);
        copy_init(CB_IN0);
        for (uint32_t r = 0; r < RT; ++r) {
            copy_tile(CB_IN0, X_TILES + r, RB + r);
        }
        mul_binary_tile_init();
        for (uint32_t r = 0; r < RT; ++r) {
            mul_binary_tile(2 * r, RB + r, 2 * r);
            mul_binary_tile(2 * r + 1, RB + r, 2 * r + 1);
        }
        fast_gelu_init();
        for (uint32_t r = 0; r < RT; ++r) {
            fast_gelu(2 * r + 1);
        }
        mul_binary_tile_init();
        for (uint32_t r = 0; r < RT; ++r) {
            mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_H);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(2 * r, CB_H, 2 * r + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_H, 2 * RT);
    cb_pop_front(CB_IN0, IN0_PAGES);
    cb_pop_front(CB_RTOK, 1);
}

// MLP down: bfp8 CB_W8, ROW_MOP ct=4, rt=RT, k_steps=2 (8 interleaved pages!)
NOINL void mlp_down() {
    TR("mlp_down", 0);
    cb_wait_front(CB_HG, 16 * RT);
    cb_reserve_back(CB_DP, 4 * RT);
    tile_regs_acquire();
    reconfig_data_format(CB_W8, CB_HG);
    MATH((llk_math_matmul_init<DOWN_FID, MM_THROTTLE, true>(CB_HG, CB_W8, 0, 4, RTM)));
    UNPACK((llk_unpack_AB_matmul_init(CB_HG, CB_W8, 0, 4, RTM, 16)));
    for (uint32_t pg = 0; pg < 8; ++pg) {
        cb_wait_front(CB_W8, PAGE_TILES);
        UNPACK(({
            for (uint32_t k = 0; k < 2; ++k) {
                llk_unpack_AB_matmul(CB_HG, CB_W8, pg * 2 + k, 4 * k, 4, RTM, 16);
            }
        }));
        MATH((llk_math_matmul<DOWN_FID, MM_THROTTLE, true>(0, 4, RTM, 2)));
        cb_pop_front(CB_W8, PAGE_TILES);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_DP);
    for (uint32_t n = 0; n < 4; ++n) {
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(r * 4 + n, CB_DP, n * RT + r);
        }
    }
    tile_regs_release();
    cb_push_back(CB_DP, 4 * RT);
    cb_pop_front(CB_HG, 16 * RT);
}

// ================================================================ H0: batched RMS, Phase-1 suffix embed, final norm + Euler
NOINL void h0_rms(uint32_t out_cb) {
    TR("h0_rms", 0);
    cb_reserve_back(CB_SCR, RT);
    tile_regs_acquire();
    mul_acc2_init(CB_IN0, CB_IN0);
    for (uint32_t r = 0; r < RT; ++r) {
        for (uint32_t k = 0; k < 32; ++k) {
            mul_acc2(CB_IN0, CB_IN0, r * 32 + k, r * 32 + k, r);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SCR);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_SCR, r);
    }
    tile_regs_release();
    cb_push_back(CB_SCR, RT);

    cb_wait_front(CB_SCR, RT);
    cb_reserve_back(out_cb, RT);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SCR);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_SCR, CB_CONST, 0, 1, RT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SCR, CB_CONST, 0, 1, RT, 1)));
    UNPACK((llk_unpack_AB_matmul(CB_SCR, CB_CONST, 0, CONST_MEAN, 1, RT, 1)));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, RT, 1)));
    binop_with_scalar_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        add_unary_tile(r, EPS_BITS);
    }
    fast_rsqrt_init();
    for (uint32_t r = 0; r < RT; ++r) {
        fast_rsqrt(r);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out_cb);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, out_cb, r);
    }
    tile_regs_release();
    cb_pop_front(CB_SCR, RT);
    cb_push_back(out_cb, RT);
}

// Phase 1 on H0 ONLY: h_at = fast_silu(x_t @ W_fused_in + b_fused_in[s]) -> CB_PART (r=0), CB_HG (r=1)
// Phase 2 (W_at2 + hoisted state_proj) runs 32x parallel across the 32 Owners; H0 then computes r_in on gathered x_new!
NOINL void h0_inproj() {
    TR("h0_inproj", 0);
    cb_reserve_back(CB_SCR16, RT);
    cb_wait_front(CB_XRES, RT);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_XRES);
    copy_init(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        copy_tile(CB_XRES, r, r);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SCR16);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_SCR16, r);
    }
    tile_regs_release();
    cb_push_back(CB_SCR16, RT);
    cb_wait_front(CB_SCR16, RT);

    cb_reserve_back(CB_PART, DH_T * (NCH - 1));
    if (RT == 2) {
        cb_reserve_back(CB_HG, 16 * RT);
    }
    for (uint32_t nb = 0; nb < 4; ++nb) {
        cb_wait_front(CB_W16, PAGE_TILES);  // W_fused_in cols nb*8..+8
        cb_wait_front(CB_WC, PAGE_TILES);   // b_fused_in[s] cols nb*8..+8
        for (uint32_t n0 = 0; n0 < 8; n0 += 4) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_WC);
            copy_init(CB_WC);
            for (uint32_t r = 0; r < RT; ++r) {
                for (uint32_t q = 0; q < 4; ++q) {
                    copy_tile(CB_WC, n0 + q, r * 4 + q);
                }
            }
            reconfig_data_format(CB_W16, CB_SCR16);
            MATH((llk_math_matmul_init<HIFI4, MM_THROTTLE, true>(CB_SCR16, CB_W16, 0, 4, RT)));
            UNPACK((llk_unpack_AB_matmul_init(CB_SCR16, CB_W16, 0, 4, RT, 1)));
            UNPACK((llk_unpack_AB_matmul(CB_SCR16, CB_W16, 0, n0, 4, RT, 1)));
            MATH((llk_math_matmul<HIFI4, MM_THROTTLE, true>(0, 4, RT, 1)));
            fast_silu_init();
            for (uint32_t i = 0; i < 4 * RT; ++i) {
                fast_silu(i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_PART);
            for (uint32_t q = 0; q < 4; ++q) {
                pack_tile<true>(q, CB_PART, nb * 8 + n0 + q);
            }
            if constexpr (RT == 2) {
                pack_reconfig_data_format(CB_HG);
                for (uint32_t q = 0; q < 4; ++q) {
                    pack_tile<true>(4 + q, CB_HG, nb * 8 + n0 + q);
                }
            }
            tile_regs_release();
        }
        cb_pop_front(CB_W16, PAGE_TILES);
        cb_pop_front(CB_WC, PAGE_TILES);
    }
    cb_push_back(CB_PART, DH_T * (NCH - 1));
    if (RT == 2) {
        cb_push_back(CB_HG, 16 * RT);
    }
    cb_pop_front(CB_SCR16, RT);

    // r_in from x_new gathered from the 32 Owners into CB_IN0
    cb_wait_front(CB_IN0, IN0_PAGES);
    h0_rms(CB_ROUT);
    cb_pop_front(CB_IN0, IN0_PAGES);
}

// Final GemmaRMSNorm + action_out_proj + Euler step on gathered x (CB_IN0)
NOINL void h0_tail(bool last) {
    TR("h0_tail", 0);
    cb_wait_front(CB_IN0, IN0_PAGES);
    h0_rms(CB_SCR16);
    cb_wait_front(CB_SCR16, RT);
    cb_wait_front(CB_XRES, RT);
    tile_regs_acquire();
    reconfig_data_format(CB_W16, CB_IN0);
    MATH((llk_math_matmul_init<HIFI4, MM_THROTTLE, true>(CB_IN0, CB_W16, 0, 1, RT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W16, 0, 1, RT, 32)));
    for (uint32_t kb = 0; kb < 4; ++kb) {
        cb_wait_front(CB_W16, PAGE_TILES);
        UNPACK(({
            for (uint32_t k = 0; k < 8; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_W16, kb * 8 + k, k, 1, RT, 32);
            }
        }));
        MATH((llk_math_matmul<HIFI4, MM_THROTTLE, true>(0, 1, RT, 8)));
        cb_pop_front(CB_W16, PAGE_TILES);
    }
    cb_wait_front(CB_W16, PAGE_TILES);  // tile 0 = b_out (row-broadcast)
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_SCR16, r, RT + r);
    }
    load(CB_W16, 0, 2 * RT);
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_XRES, r, 2 * RT + 1 + r);
    }
    for (uint32_t r = 0; r < RT; ++r) {
        fma3(r, RT + r, 2 * RT);  // v = r_f * (x @ Wout') + b_out
        fscale(r, g_dt_bits);     // dt * v (runtime from ctrl_buf!)
        fadd(r, 2 * RT + 1 + r, r);
    }
    tile_regs_commit();
    cb_pop_front(CB_XRES, RT);
    cb_reserve_back(CB_XRES, RT);
    if (last) {
        cb_reserve_back(CB_ROUT, RT);
    }
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < RT; ++r) {
        pack_tile<true>(r, CB_XRES, r);
    }
    if (last) {
        pack_reconfig_data_format(CB_ROUT);
        for (uint32_t r = 0; r < RT; ++r) {
            pack_tile<true>(r, CB_ROUT, r);
        }
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    if (last) {
        cb_push_back(CB_ROUT, RT);
    }
    cb_pop_front(CB_W16, PAGE_TILES);
    cb_pop_front(CB_SCR16, RT);
    cb_pop_front(CB_IN0, IN0_PAGES);
}

NOINL void h0_emit_xt() {
    TR("h0_emit_xt", 0);
    cb_wait_front(CB_IN0, IN0_PAGES);
    for (uint32_t p = 0; p < 5; ++p) {
        cb_wait_front(CB_W16, PAGE_TILES);
        cb_pop_front(CB_W16, PAGE_TILES);
    }
    cb_wait_front(CB_XRES, RT);
    cb_reserve_back(CB_ROUT, RT);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_XRES, r, r);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_ROUT, r);
    }
    tile_regs_release();
    cb_push_back(CB_ROUT, RT);
    cb_pop_front(CB_IN0, IN0_PAGES);
}

void run_h0(uint32_t ngen) {
    cb_wait_front(CB_Q, RT);
    cb_reserve_back(CB_XRES, RT);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_Q, r, r);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_XRES, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_pop_front(CB_Q, RT);
    for (uint32_t g = 0; g < ngen; ++g) {
        TR("h0_gen", g);
        const uint32_t l = g % N_LAYERS;
        if (l == 0) {
            if (g > 0) {
                h0_tail(false);
            }
            h0_inproj();
        } else {
            cb_wait_front(CB_IN0, IN0_PAGES);
            h0_rms(CB_ROUT);
            cb_pop_front(CB_IN0, IN0_PAGES);
        }
        cb_wait_front(CB_IN0, IN0_PAGES);  // x_mid
        h0_rms(CB_ROUT);
        cb_pop_front(CB_IN0, IN0_PAGES);
    }
    if (ngen % N_LAYERS == 0) {
        h0_tail(true);
    } else {
        h0_emit_xt();
    }
}

}  // namespace

void kernel_main() {
    me.bits = get_arg_val<uint32_t>(A_ROLE);
    me.kind = get_arg_val<uint32_t>(A_PAIR_KIND);
    me.head = get_arg_val<uint32_t>(A_HEAD);
    me.ur = get_arg_val<uint32_t>(A_UNIT_R);
    me.kc = get_arg_val<uint32_t>(A_UNIT_KC);
    me.npre = get_arg_val<uint32_t>(A_UNIT_NPRE);
    me.kt0 = get_arg_val<uint32_t>(A_UNIT_KT0);
    me.n = get_arg_val<uint32_t>(A_OWNER_N);
    if ((me.bits & (R_PAIR | R_UNIT | R_OWNER | R_MLP | R_H0)) == 0) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_QKVO);
    cb_wait_front(CB_SYNC, 1);
    const uint32_t ngen = read_tile_value(CB_SYNC, 0, S_CTRL * 4 + 0);
    g_dt_bits = read_tile_value(CB_SYNC, 0, S_CTRL * 4 + 1);
    cb_pop_front(CB_SYNC, 1);
    cb_wait_front(CB_CONST, N_CONST);
    if (me.has(R_PAIR) && me.kind != PK_V) {
        cb_wait_front(CB_TAB, 4 * RT);
    }
    if (me.has(R_OWNER)) {
        owner_init_state();
    }
    if (me.has(R_UNIT)) {
        cb_wait_front(CB_MASK, ROWLOOP ? RT * CHT : CHT);
    }
    if (me.has(R_H0)) {
        run_h0(ngen);
        return;
    }
    for (uint32_t g = 0; g < ngen; ++g) {
        TR("gen", g);
        const uint32_t l = g % N_LAYERS;
        if (me.has(R_OWNER) && l == 0) {
            owner_inproj(g > 0);
        }
        if (me.has(R_PAIR)) {
            pair_qkv();
        }
        if constexpr (ROWLOOP) {
            if (me.has(R_UNIT)) {
                unit_attention_rl();
            }
        } else {
            if (me.has(R_UNIT)) {
                unit_attention();
            }
            if (me.has(R_MERGER)) {
                merge();
            }
        }
        if (me.has(R_OWNER)) {
            owner_oproj();
        }
        if (me.has(R_MLP)) {
            mlp_upgate();
            mlp_down();
        }
        if (me.has(R_OWNER)) {
            owner_reduce();
        }
    }
}
