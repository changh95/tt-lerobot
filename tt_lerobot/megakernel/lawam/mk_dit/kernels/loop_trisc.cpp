// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DIT_LOOP megakernel, TRISC: 16-layer AlternateVLDiT x N Euler steps on 8x8 = 64 cores.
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
#include "loop_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void dl_calculate_gelu_fast() {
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
inline void dl_gelu_fast_init() {}
// Fast non-interleaved degree-4 2^f exp (zero SFPU LREG spills, max rel err 2.7e-6!)
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void dl_calculate_exp21() {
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
}  // namespace ckernel::sfpu
#endif

#define NOINL __attribute__((noinline, noclone))

using namespace dlx;

namespace {

#ifdef DL_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(DL_FID);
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
ALWI void mm_init_f2(uint32_t in0, uint32_t in1) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, 2, 1, 1)));
}
template <MathFidelity F = FID>
ALWI void mm_f2(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1, 2, 1, 1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, 2, 1)));
}
NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o, VectorMode::R); }
NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o, VectorMode::R); }
NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o, VectorMode::R); }
NOINL void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits, VectorMode::R); }
NOINL void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits, VectorMode::R); }
NOINL void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile<RsqrtMode::Fast>(a, VectorMode::R); }
NOINL void frecip(uint32_t a) { recip_tile_init(); recip_tile(a, VectorMode::R); }
NOINL void fsilu(uint32_t a) { silu_tile_init(); silu_tile(a); }
NOINL void frelu(uint32_t a) {
    relu_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _relu_min_,
                         (sfpi::vFloat, APPROX, 8, uint32_t), a, VectorMode::R, 0));
}
NOINL void fgelu_tanh(uint32_t a) {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::dl_gelu_fast_init));
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dl_calculate_gelu_fast, (DST_ACCUM_MODE, 4), a, VectorMode::R));
}
ALWI void fexp_fast_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::dl_gelu_fast_init)); }
ALWI void fexp_fast(uint32_t a) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dl_calculate_exp21, (DST_ACCUM_MODE), a, VectorMode::RC));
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

// DST[0..nj-1] += sum_k in0[k] @ W_k,j + (add_bias ? C_E0 @ b_j : 0)
template <MathFidelity F = FID>
NOINL void mm_col(uint32_t in0, uint32_t K, uint32_t nj, bool add_bias) {
    if (nj == 2) {
        mm_init_f2<F>(in0, CB_W);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t w = ws.next();
            mm_f2<F>(in0, CB_W, k, w, 0);
            ws.done2();
        }
        if (add_bias) {
            mm_init_f2<FID>(CB_CONST, CB_W);
            const uint32_t w = ws.next();
            mm_f2<FID>(CB_CONST, CB_W, C_E0, w, 0);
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

struct Me {
    uint32_t idx, role, dit_pad, eenc_pad, edec_pad;
    uint32_t nsteps, dt, vlm_m, eps_blk, eps_out;
    bool own() const { return role & R_OWN; }
    bool att() const { return role & R_ATT; }
    bool att1() const { return role & R_ATT1; }
    bool hub() const { return role & R_HUB; }
    bool phub() const { return role & R_PHUB; }
};
Me me;

// Save owner's DST[0] to fp32 CB_XR and emit packed partial stats (S0 | Q0) -> CB_STO (merged 2 sections!)
NOINL void owner_save_stats(bool pop_old) {
    fmul(0, 0, 1);
    tile_regs_commit();
    if (pop_old) {
        cb_pop_front(CB_XR, 1);
    }
    cb_reserve_back(CB_XR, 1);
    cb_reserve_back(CB_SUM, 2);
    tile_regs_wait();
    pack_to(0, CB_XR, 0);
    pack_reconfig_data_format(CB_SUM);
    pack_tile<true>(0, CB_SUM, 0);
    pack_tile<true>(1, CB_SUM, 1);
    tile_regs_release();
    cb_push_back(CB_XR, 1);
    cb_push_back(CB_SUM, 2);

    cb_wait_front(CB_SUM, 2);
    cb_reserve_back(CB_STO, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi2>(CB_SUM, CB_CONST);
    mm_f<MathFidelity::HiFi2>(CB_SUM, CB_CONST, 0, C_L0, 0);
    mm_f<MathFidelity::HiFi2>(CB_SUM, CB_CONST, 1, C_L1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_pop_front(CB_SUM, 2);
}

// Partial hub (c in 28, 29, 30): sum 8 CB_ST tiles -> CB_OUT32[0] -> Hub 31!
NOINL void phub_sum8() {
    cb_wait_front(CB_ST, ST_CAP);
    cb_reserve_back(CB_OUT32, 4);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi2>(CB_ST, CB_CONST);
    for (uint32_t i = 0; i < 8; ++i) {
        mm_f<MathFidelity::HiFi2>(CB_ST, CB_CONST, i, C_IDENT, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_OUT32, 0);
    tile_regs_release();
    cb_push_back(CB_OUT32, 4);
    cb_pop_front(CB_ST, ST_CAP);
}

// H_S (hub c=31): 1-section fused sum_i=0..10 CB_ST[i] @ (C_B0, C_B1) -> [mu, rstd] -> CB_OUT32[0..1] (zero CB_TOT!)
NOINL void hs_compute_mr(uint32_t eps) {
    cb_wait_front(CB_ST, ST_CAP);
    cb_reserve_back(CB_OUT32, 4);
    tile_regs_acquire();
    mm_init_f2<MathFidelity::HiFi2>(CB_ST, CB_CONST);
    for (uint32_t i = 0; i < 11; ++i) {
        mm_f2<MathFidelity::HiFi2>(CB_ST, CB_CONST, i, C_B0, 0);
    }
    fmul(0, 0, 2);
    fsub(1, 2, 2);
    faddc(2, eps);
    frsqrt(2);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT32);
    pack_tile<true>(0, CB_OUT32, 0);
    pack_tile<true>(2, CB_OUT32, 1);
    tile_regs_release();
    cb_push_back(CB_OUT32, 4);
    cb_pop_front(CB_ST, ST_CAP);
}

// Owner emits bfp8 x_hat -> CB_FO8[0]
// mode: 0 = affine-free LN ((x - mu) * rstd), 1 = AdaLN + action_time_emb, 2 = AdaLN only (output head)
NOINL void owner_emit_xhat(uint32_t mode) {
    cb_wait_front(CB_MR, 2);
    cb_wait_front(CB_XR, 1);
    if (mode >= 1) {
        cb_wait_front(CB_MOD, 2);
    }
    cb_reserve_back(CB_FO8, 2);
    tile_regs_acquire();
    load(CB_XR, 0, 0);
    reconfig_data_format_srca(CB_MR);
    copy_init(CB_MR);
    copy_tile(CB_MR, 0, 1);  // mu
    copy_tile(CB_MR, 1, 2);  // rstd
    fsub(0, 1, 0);
    fmul(0, 2, 0);
    if (mode >= 1) {
        reconfig_data_format_srca(CB_MOD);
        copy_init(CB_MOD);
        copy_tile(CB_MOD, 0, 3);  // 1 + scale
        copy_tile(CB_MOD, 1, 4);  // shift
        fmul(0, 3, 0);
        fadd(0, 4, 0);
        if (mode == 1) {
            load(CB_POS, 0, 5);  // action_time_emb
            fadd(0, 5, 0);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_FO8, 0);
    tile_regs_release();
    cb_push_back(CB_FO8, 2);
    cb_pop_front(CB_MR, 2);
    if (mode >= 1) {
        cb_pop_front(CB_MOD, 2);
    }
}

// 2-way parallel cross-attention on R_ATT (0..15, half 0 + merge) & R_ATT1 (32..47, half 1); self-attention on R_ATT
NOINL void att_scores(uint32_t kind, uint32_t kv_cb, uint32_t k_off, uint32_t n) {
    mm_init_f(CB_QL, kv_cb, 1);
    for (uint32_t jj = 0; jj < n; ++jj) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f(CB_QL, kv_cb, d, k_off + jj * HD_T + d, jj);
        }
    }
    if (kind == 0) {
        mm_init_f<HIFI4>(CB_CONST, CB_VMASK);
        for (uint32_t jj = 0; jj < n; ++jj) {
            mm_f<HIFI4>(CB_CONST, CB_VMASK, C_IDENT, jj, jj);
        }
    } else if (kind == 2) {
        mm_init_f<HIFI4>(CB_CONST, CB_CONST);
        mm_f<HIFI4>(CB_CONST, CB_CONST, C_IDENT, C_MASK_SELF, 0);
    }
}

NOINL void run_att(uint32_t l) {
    cb_wait_front(CB_QL, 6);
    const bool cross = (l & 1) == 0;
    const bool is1 = me.att1();
    const uint32_t kind = cross ? ((l & 2) ? 1u : 0u) : 2u;
    const uint32_t bi = l >> 2;
    const uint32_t vhalf0 = (me.vlm_m + 1u) >> 1;
    const uint32_t KT = (kind == 0) ? (is1 ? (me.vlm_m - vhalf0) : vhalf0)
                                    : ((kind == 1) ? IMG_HALF : 1u);
    const uint32_t kv_cb = (kind == 0) ? CB_KV_VLM : ((kind == 1) ? CB_KV_IMG : CB_QL);
    const uint32_t k_off = (kind == 0) ? (bi * 2 * VLM_HALF_MAX * HD_T)
                                       : ((kind == 1) ? (bi * 2 * IMG_HALF * HD_T) : 2u);
    const uint32_t v_off = (kind == 0) ? (k_off + KT * HD_T)
                                       : ((kind == 1) ? (k_off + IMG_HALF * HD_T) : 4u);

    // 1-section Q@K^T (KT <= 8 fits in DST[0..7]!) -> fp32 CB_A32[0..KT-1] & bf16 CB_S16[32..32+KT-1]
    cb_reserve_back(CB_A32, AP_CAP);
    cb_reserve_back(CB_S16, S16_CAP);
    tile_regs_acquire();
    att_scores(kind, kv_cb, k_off, KT);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_A32);
    for (uint32_t jj = 0; jj < KT; ++jj) {
        pack_tile<true>(jj, CB_A32, jj);
    }
    pack_reconfig_data_format(CB_S16);
    for (uint32_t jj = 0; jj < KT; ++jj) {
        pack_tile<true>(jj, CB_S16, S16_OFF + jj);
    }
    tile_regs_release();
    cb_push_back(CB_A32, AP_CAP);
    cb_push_back(CB_S16, S16_CAP);

    // Row max -> CB_M -> broadcast CB_MF
    cb_wait_front(CB_S16, S16_CAP);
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

    // P = exp(S - m) from fp32 CB_A32[0..KT-1] -> fp32 CB_AP[16..16+KT-1] (1 section for VLM/SELF, 2x4 for IMG!)
    cb_wait_front(CB_A32, AP_CAP);
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_AP, AP_CAP);
    const uint32_t chunk = (KT == 8u) ? 4u : KT;
    for (uint32_t j0 = 0; j0 < KT; j0 += chunk) {
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        reconfig_data_format_srca(CB_A32);
        copy_init(CB_A32);
        for (uint32_t jj = 0; jj < chunk; ++jj) {
            copy_tile(CB_A32, j0 + jj, jj);
        }
        sub_binary_tile_init();
        for (uint32_t jj = 0; jj < chunk; ++jj) {
            sub_binary_tile(jj, 7, jj, VectorMode::R);
        }
        exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();
        for (uint32_t jj = 0; jj < chunk; ++jj) {
            exp_tile<false, false, InputClamping::ClampToNegative, 8, false>(jj, VectorMode::R);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_AP);
        for (uint32_t jj = 0; jj < chunk; ++jj) {
            pack_tile<true>(jj, CB_AP, AP_P + j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_AP, AP_CAP);
    cb_pop_front(CB_A32, AP_CAP);

    // Compute (l, num_0, num_1) = (P @ ONES, P @ V), then online-softmax merge for cross-attention!
    cb_wait_front(CB_AP, AP_CAP);
    if (cross && is1) {
        cb_reserve_back(CB_OUT32, 4);
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_AP, CB_CONST);
        for (uint32_t j = 0; j < KT; ++j) {
            mm_f<HIFI4>(CB_AP, CB_CONST, AP_P + j, C_ONES, 0);
        }
        mm_init_f2(CB_AP, kv_cb);
        for (uint32_t j = 0; j < KT; ++j) {
            mm_f2(CB_AP, kv_cb, AP_P + j, v_off + j * HD_T, 1);
        }
        load(CB_MF, 0, 3);  // m1
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT32);
        pack_tile<true>(3, CB_OUT32, 0);  // m1
        pack_tile<true>(0, CB_OUT32, 1);  // l1
        pack_tile<true>(1, CB_OUT32, 2);  // num1_0
        pack_tile<true>(2, CB_OUT32, 3);  // num1_1
        tile_regs_release();
        cb_push_back(CB_OUT32, 4);
    } else {
        cb_reserve_back(CB_FO8, 2);
        tile_regs_acquire();
        mm_init_f<HIFI4>(CB_AP, CB_CONST);
        for (uint32_t j = 0; j < KT; ++j) {
            mm_f<HIFI4>(CB_AP, CB_CONST, AP_P + j, C_ONES, 0);
        }
        mm_init_f2(CB_AP, kv_cb);
        for (uint32_t j = 0; j < KT; ++j) {
            mm_f2(CB_AP, kv_cb, AP_P + j, v_off + j * HD_T, 1);
        }
        if (cross) {
            // Online-softmax merge with partner R_ATT1 (m1, l1, num1_0, num1_1) in CB_AM[0..3]!
            cb_wait_front(CB_AM, 4);
            load(CB_MF, 0, 3);  // m0
            load(CB_AM, 0, 4);  // m1
            fsub(3, 4, 5);      // m0 - m1
            frelu(5);           // relu(m0 - m1)
            fadd(5, 4, 5);      // m = max(m0, m1)
            fsub(3, 5, 3);      // m0 - m <= 0
            fsub(4, 5, 4);      // m1 - m <= 0
            exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();
            exp_tile<false, false, InputClamping::ClampToNegative, 8, false>(3, VectorMode::R);  // w0
            exp_tile<false, false, InputClamping::ClampToNegative, 8, false>(4, VectorMode::R);  // w1
            reconfig_data_format_srca(CB_AM);
            copy_init(CB_AM);
            copy_tile(CB_AM, 1, 5);  // l1
            copy_tile(CB_AM, 2, 6);  // num1_0
            copy_tile(CB_AM, 3, 7);  // num1_1
            mul_binary_tile_init();
            mul_binary_tile(0, 3, 0, VectorMode::R);
            mul_binary_tile(1, 3, 1, VectorMode::R);
            mul_binary_tile(2, 3, 2, VectorMode::R);
            mul_binary_tile(5, 4, 5, VectorMode::R);
            mul_binary_tile(6, 4, 6, VectorMode::R);
            mul_binary_tile(7, 4, 7, VectorMode::R);
            add_binary_tile_init();
            add_binary_tile(0, 5, 0, VectorMode::R);
            add_binary_tile(1, 6, 1, VectorMode::R);
            add_binary_tile(2, 7, 2, VectorMode::R);
            cb_pop_front(CB_AM, 4);
        }
        frecip(0);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1, VectorMode::R);
        mul_binary_tile(2, 0, 2, VectorMode::R);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_FO8);
        pack_tile<true>(1, CB_FO8, 0);
        pack_tile<true>(2, CB_FO8, 1);
        tile_regs_release();
        cb_push_back(CB_FO8, 2);
    }
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_AP, AP_CAP);
    cb_pop_front(CB_QL, 6);
}

}  // namespace

void kernel_main() {
    ws.t = 0;
    me.idx = get_arg_val<uint32_t>(A_IDX);
    me.role = get_arg_val<uint32_t>(A_ROLE);
    me.dit_pad = get_arg_val<uint32_t>(A_DIT_PAD);
    me.eenc_pad = get_arg_val<uint32_t>(A_EENC_PAD);
    me.edec_pad = get_arg_val<uint32_t>(A_EDEC_PAD);
    me.nsteps = get_common_arg_val<uint32_t>(C_NSTEPS);
    me.dt = get_common_arg_val<uint32_t>(C_DT);
    me.vlm_m = get_common_arg_val<uint32_t>(C_VLM_M);
    me.eps_blk = get_common_arg_val<uint32_t>(C_EPS_BLK);
    me.eps_out = get_common_arg_val<uint32_t>(C_EPS_OUT);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_XN, CB_W, CB_OUT16);
    cb_wait_front(CB_CONST, N_CONST);
    if (me.own()) cb_wait_front(CB_POS, 1);
    if (me.att() || me.att1()) {
        cb_wait_front(CB_VMASK, VLM_HALF_MAX);
        cb_wait_front(CB_KV_VLM, KV_VLM_CAP);
        cb_wait_front(CB_KV_IMG, KV_IMG_CAP);
    }

    for (uint32_t step = 0; step < me.nsteps; ++step) {
        // 1) Action encoder: hub emits bf16(x_t), owners run W1 + SiLU -> gather -> W2 -> x0 + stats
        if (me.hub()) {
            if (step == 0) {
                cb_wait_front(CB_MR, 2);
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
                cb_pop_front(CB_MR, 2);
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
            cb_wait_front(CB_QL, 6);
            cb_reserve_back(CB_FO8, 2);
            tile_regs_acquire();
            mm_col(CB_QL, 1, 1, true);
            fsilu(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_FO8, 0);
            tile_regs_release();
            cb_push_back(CB_FO8, 2);
            cb_pop_front(CB_QL, 6);

            cb_wait_front(CB_O, DT);
            tile_regs_acquire();
            mm_col(CB_O, DT, 1, true);
            cb_pop_front(CB_O, DT);
            owner_save_stats(false);
            skip_w(me.eenc_pad);
        }
        if (me.phub()) {
            phub_sum8();
        }
        if (me.hub()) {
            hs_compute_mr(me.eps_blk);
        }

        // 2) 16 AlternateVLDiT blocks
        for (uint32_t l = 0; l < NBLK; ++l) {
            if (me.own()) {
                owner_emit_xhat(1);  // AdaLN + action_time_emb
            }
            const bool cross = (l & 1) == 0;
            if (cross) {
                if (me.own()) {
                    cb_wait_front(CB_XN, DT);
                    tile_regs_acquire();
                    mm_col(CB_XN, DT, 1, true);  // q_c (pre-scaled 1/8)
                    tile_regs_commit();
                    cb_reserve_back(CB_OUT16, 4);
                    tile_regs_wait();
                    pack_to(0, CB_OUT16, 0);
                    tile_regs_release();
                    cb_push_back(CB_OUT16, 4);
                    cb_pop_front(CB_XN, DT);
                }
            } else {
                cb_wait_front(CB_XN, DT);
                if (me.own()) {
                    // Q then K
                    tile_regs_acquire();
                    mm_col(CB_XN, DT, 2, true);  // DST[0]=q, DST[1]=k
                    tile_regs_commit();
                    cb_reserve_back(CB_OUT16, 4);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_OUT16);
                    pack_tile<true>(0, CB_OUT16, 0);
                    pack_tile<true>(1, CB_OUT16, 1);
                    tile_regs_release();
                    cb_push_back(CB_OUT16, 4);
                } else {
                    // V
                    tile_regs_acquire();
                    mm_col(CB_XN, DT, 1, true);
                    skip_w(1);
                    tile_regs_commit();
                    cb_reserve_back(CB_OUT16, 4);
                    tile_regs_wait();
                    pack_to(0, CB_OUT16, 0);
                    tile_regs_release();
                    cb_push_back(CB_OUT16, 4);
                }
                cb_pop_front(CB_XN, DT);
            }

            if (me.att() || (cross && me.att1())) {
                run_att(l);
            }

            // O-proj + residual + LN3 stats
            if (me.own()) {
                cb_wait_front(CB_O, DT);
                tile_regs_acquire();
                mm_col(CB_O, DT, 1, true);
                if (l & 1) {
                    skip_w(1);
                }
                cb_wait_front(CB_XR, 1);
                load(CB_XR, 0, 1);
                fadd(0, 1, 0);
                cb_pop_front(CB_O, DT);
                owner_save_stats(true);
            }
            if (me.phub()) {
                phub_sum8();
            }
            if (me.hub()) {
                hs_compute_mr(me.eps_blk);
            }
            if (me.own()) {
                owner_emit_xhat(0);  // affine-free LN3
            }

            // FF0: 2 f-tiles per core + Horner GELU -> bfp8 CB_FO8[0..1]
            cb_wait_front(CB_XN, DT);
            tile_regs_acquire();
            mm_col<MLP_FID>(CB_XN, DT, 2, true);
            fgelu_tanh(0);
            fgelu_tanh(1);
            tile_regs_commit();
            cb_reserve_back(CB_FO8, 2);
            tile_regs_wait();
            pack_reconfig_data_format(CB_FO8);
            pack_tile<true>(0, CB_FO8, 0);
            pack_tile<true>(1, CB_FO8, 1);
            tile_regs_release();
            cb_push_back(CB_FO8, 2);
            cb_pop_front(CB_XN, DT);

            // FF2: 2 K-groups of 64 bfp8 tiles each
            cb_wait_front(CB_FL, FL_CAP);
            if (!me.own()) {
                // Group 1 partial -> fp32 CB_OUT32[0] -> owner
                tile_regs_acquire();
                mm_col<MLP_FID>(CB_FL, KG_T, 1, false);
                tile_regs_commit();
                cb_reserve_back(CB_OUT32, 4);
                tile_regs_wait();
                pack_to(0, CB_OUT32, 0);
                tile_regs_release();
                cb_push_back(CB_OUT32, 4);
                cb_pop_front(CB_FL, FL_CAP);
            } else {
                // Group 0 partial + bias + Group 1 partial + residual
                tile_regs_acquire();
                mm_col<MLP_FID>(CB_FL, KG_T, 1, true);
                skip_w(1);
                cb_pop_front(CB_FL, FL_CAP);
                cb_wait_front(CB_PT, 1);
                load(CB_PT, 0, 1);
                fadd(0, 1, 0);
                cb_pop_front(CB_PT, 1);
                cb_wait_front(CB_XR, 1);
                load(CB_XR, 0, 2);
                fadd(0, 2, 0);
                owner_save_stats(true);
            }
            if (me.phub()) {
                phub_sum8();
            }
            if (me.hub()) {
                hs_compute_mr((l + 1 == NBLK) ? me.eps_out : me.eps_blk);
            }
        }
        skip_w(me.dit_pad);

        // 3) Output head: AdaLN_out -> folded (proj_out_2 @ dec1 + ReLU) -> dec2 -> Euler update!
        if (me.own()) {
            owner_emit_xhat(2);  // AdaLN_out (no pos emb)
            cb_wait_front(CB_XN, DT);
            tile_regs_acquire();
            mm_col(CB_XN, DT, 1, true);  // folded proj_out_2 @ dec1
            frelu(0);
            tile_regs_commit();
            cb_reserve_back(CB_FO8, 2);
            tile_regs_wait();
            pack_to(0, CB_FO8, 0);
            tile_regs_release();
            cb_push_back(CB_FO8, 2);
            cb_pop_front(CB_XR, 1);
            cb_pop_front(CB_XN, DT);
        }

        if (me.hub()) {
            cb_wait_front(CB_O, DT);
            tile_regs_acquire();
            mm_col(CB_O, DT, 1, true);  // v = d1 @ W_d2 + b_d2 (fp32)
            cb_pop_front(CB_O, DT);
            fscale(0, me.dt);
            load(CB_CONST, C_ACT_ROW, 2);
            fmul(0, 2, 0);              // dt * v * act_row_mask (rows 0..7 only)
            cb_wait_front(CB_A, 1);
            load(CB_A, 0, 1);
            fadd(1, 0, 1);              // x_t += dt * v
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
        if (me.own()) {
            skip_w(me.edec_pad);
        }
    }
    if (me.hub()) cb_pop_front(CB_A, 1);
    if (me.own()) cb_pop_front(CB_POS, 1);
    if (me.att() || me.att1()) {
        cb_pop_front(CB_VMASK, VLM_HALF_MAX);
        cb_pop_front(CB_KV_VLM, KV_VLM_CAP);
        cb_pop_front(CB_KV_IMG, KV_IMG_CAP);
    }
}
