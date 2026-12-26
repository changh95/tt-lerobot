// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (NAT_DECODE) TRISC:
//   - 1-Column-Per-Bank 64-core 16L LFM2-350M autoregressive decode engine (bfp8 or bf16 via DEC_W_BF16!)
//   - Overlapped exact unfolded RMSNorm (H0 HiFi3 sum + fast_rms_rsqrt, Owners apply gamma[33] in fp32 DST!)
//   - 100% local in-L1 ShortConv (L_cache=3) on Owners (y=0..3)
//   - 100% single-core FlashAttention (y=0,1) + QK-RMSNorm + RoPE (y=0..2), dynamic PT in {6,8,12}
//   - Full fp32 out_proj & w_down partials + exact fp32 residual accumulation
//   - On-device bf16 HiFi4 25,600-vocab lm_head (12 or 13 logit tiles/core!)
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
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "nat_common.hpp"
#include "nd_defs.hpp"

using namespace nd;

namespace {

constexpr uint32_t EPS_RMS = get_compile_time_arg_val(DT_EPS);
constexpr uint32_t INV_1024 = 0x3A800000u;
constexpr uint32_t INV_64 = 0x3C800000u;

#ifdef DEC_MM_FID
constexpr MathFidelity DEC_FID = static_cast<MathFidelity>(DEC_MM_FID);
#else
constexpr MathFidelity DEC_FID = MathFidelity::HiFi3;
#endif
#ifdef DEC_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(DEC_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi3;
#endif

ALWI void fast_silu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::nat_silu_fast_init)); }
ALWI void fast_silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, nat_silu_fast, (DST_ACCUM_MODE), idst, VectorMode::R));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::nat_exp21_fast_init)); }
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, nat_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::R));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::nat_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, nat_recip_fast, (DST_ACCUM_MODE), idst, VectorMode::R));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::nat_rsqrt_fast_init)); }
template <uint32_t SCALE_BITS, uint32_t EPS_BITS>
ALWI void fast_rms_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, nat_rms_rsqrt_fast, (SCALE_BITS, EPS_BITS, DST_ACCUM_MODE), idst,
        VectorMode::R));
}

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

ALWI void mul_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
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
ALWI void fpu_mul_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_mul(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}

NAT_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
NAT_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
NAT_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
NAT_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
NAT_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
NAT_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Stream K tiles against `ct` output tiles using uniform DPAGE_T pages from CB_W!
// Requirement: (K * ct) % DPAGE_T == 0 and DPAGE_T % ct == 0 -> k_per_page = DPAGE_T / ct!
NAT_NOINL void stream_mm_w(uint32_t in0_cb, uint32_t in0_k0, uint32_t K, uint32_t ct, uint32_t dst0) {
    const uint32_t kpp = DPAGE_T / ct;
    const uint32_t npg = K / kpp;
    reconfig_data_format(CB_W, in0_cb);
    MATH((llk_math_matmul_init<DEC_FID, MM_THROTTLE, true>(in0_cb, CB_W, 0, ct, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0_cb, CB_W, 0, ct, 1, K)));
    for (uint32_t pg = 0; pg < npg; ++pg) {
        cb_wait_front(CB_W, DPAGE_T);
        UNPACK(({
            for (uint32_t k = 0; k < kpp; ++k) {
                llk_unpack_AB_matmul(in0_cb, CB_W, in0_k0 + pg * kpp + k, ct * k, ct, 1, K);
            }
        }));
        MATH((llk_math_matmul<DEC_FID, MM_THROTTLE, true>(dst0, ct, 1, kpp)));
        cb_pop_front(CB_W, DPAGE_T);
    }
}

// ------------------------------------------------------------------ H0: Fast RMS r computation (overlapped!)
NAT_OS void h0_rms_trisc() {
    cb_wait_front(CB_H0_SQ, D_T);
    cb_reserve_back(CB_H0_R, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi3>(CB_H0_SQ, CB_CONST);
    for (uint32_t k = 0; k < D_T; ++k) {
        mm_f<MathFidelity::HiFi3>(CB_H0_SQ, CB_CONST, k, CONST_ONES, 0);
    }
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_1024, EPS_RMS>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_H0_R, 0);
    tile_regs_release();
    cb_pop_front(CB_H0_SQ, D_T);
    cb_push_back(CB_H0_R, 1);
}

// ------------------------------------------------------------------ On-device bf16 HiFi4 25,600-vocab lm_head
NAT_OS void lm_head_trisc(uint32_t lm_tiles) {
    cb_wait_front(CB_IN0, D_T);
    reconfig_data_format(CB_WLM, CB_IN0);
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE, true>(CB_IN0, CB_WLM, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_WLM, 0, 1, 1, D_T)));
    for (uint32_t t = 0; t < lm_tiles; ++t) {
        cb_reserve_back(CB_O32, 1);
        tile_regs_acquire();
        for (uint32_t kb = 0; kb < 4; ++kb) {
            cb_wait_front(CB_WLM, LM_PAGE_T);
            UNPACK(({
                for (uint32_t k = 0; k < LM_PAGE_T; ++k) {
                    llk_unpack_AB_matmul(CB_IN0, CB_WLM, kb * LM_PAGE_T + k, k, 1, 1, D_T);
                }
            }));
            MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE, true>(0, 1, 1, LM_PAGE_T)));
            cb_pop_front(CB_WLM, LM_PAGE_T);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
    }
    cb_pop_front(CB_IN0, D_T);
}

// ------------------------------------------------------------------ Owner: emit (x_g, x_sq) from DST[0] = x
NAT_OS void owner_pack_xg_sq_from_xres(uint32_t gamma_idx) {
    // Assumes x[m] is at front of CB_XRES (1 fp32 tile); leaves CB_XRES untouched (peeks tile 0)!
    cb_wait_front(CB_XRES, 1);
    tile_regs_acquire();
    load(CB_XRES, 0, 0);            // DST[0] = x
    load(CB_GAMMA, gamma_idx, 1);   // DST[1] = gamma
    fmul(0, 1, 2);                  // DST[2] = x_g = x * gamma
    fmul(0, 0, 3);                  // DST[3] = x_sq = x * x
    tile_regs_commit();
    cb_reserve_back(CB_O16, 1);
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(2, CB_O16, 0);
    pack_to(3, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O16, 1);
    cb_push_back(CB_O32, 1);
}

// ------------------------------------------------------------------ ShortConv on Owners (y=0..3): in_proj + conv1d!
NAT_OS void shortconv_trisc(uint32_t cidx) {
    cb_wait_front(CB_IN0, D_T);
    cb_wait_front(CB_CS_IN, 2);
    tile_regs_acquire();
    // 3 sequential ct=1 matmuls: DST[0]=B, DST[1]=C, DST[2]=X (each 32 K-tiles!)
    stream_mm_w(CB_IN0, 0, D_T, 1, 0);
    stream_mm_w(CB_IN0, 0, D_T, 1, 1);
    stream_mm_w(CB_IN0, 0, D_T, 1, 2);
    // Multiply B, C, X by overlapped scalar r_1 from CB_ROUT!
    cb_wait_front(CB_ROUT, 1);
    load(CB_ROUT, 0, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 3, 0);  // B
    mul_binary_tile(1, 3, 1);  // C
    mul_binary_tile(2, 3, 2);  // X
    // bx_new = B * X -> DST[0] (keep copy in DST[3] for CB_CS_OUT!)
    fmul(0, 2, 0);
    // Pack bx_new FIRST? No, keep DST[0]=bx_new, compute conv_out in DST[2]:
    // Load conv_w rows via add_tiles_bcast_rows: row 0=w2(t), row 1=w1(t-1), row 2=w0(t-2)
    reconfig_data_format(CB_CONST, CB_CW);
    add_bcast_rows_init(CB_CONST, CB_CW);
    add_tiles_bcast_rows(CB_CONST, CB_CW, CONST_ZERO, cidx, 3, 0);  // w2
    add_tiles_bcast_rows(CB_CONST, CB_CW, CONST_ZERO, cidx, 4, 1);  // w1
    add_tiles_bcast_rows(CB_CONST, CB_CW, CONST_ZERO, cidx, 5, 2);  // w0
    // DST[2] = w2 * bx_new
    fmul(0, 3, 2);
    // DST[6] = s1 (CB_CS_IN[1]), DST[7] = s0 (CB_CS_IN[0])
    reconfig_data_format_srca(CB_CS_IN);
    copy_init(CB_CS_IN);
    copy_tile(CB_CS_IN, 1, 6);  // s1 = bx[t-1]
    copy_tile(CB_CS_IN, 0, 7);  // s0 = bx[t-2]
    fmul(6, 4, 6);              // w1 * s1
    fmul(7, 5, 7);              // w0 * s0
    fadd(2, 6, 2);
    fadd(2, 7, 2);              // conv_out in DST[2]
    fmul(1, 2, 1);              // y_conv = C * conv_out in DST[1]!
    tile_regs_commit();

    cb_pop_front(CB_IN0, D_T);
    cb_pop_front(CB_ROUT, 1);
    cb_pop_front(CB_CS_IN, 2);

    cb_reserve_back(CB_CS_OUT, 1);
    cb_reserve_back(CB_O16, 1);
    tile_regs_wait();
    pack_to(0, CB_CS_OUT, 0);  // bx_new -> BRISC updates conv_state!
    pack_to(1, CB_O16, 0);     // y_conv -> BRISC sends to H1!
    tile_regs_release();
    cb_push_back(CB_CS_OUT, 1);
    cb_push_back(CB_O16, 1);
}

// ------------------------------------------------------------------ FullAttn QKV + QK-RMSNorm + RoPE on y=0..3
NAT_OS void qkv_trisc(uint32_t role, uint32_t aidx) {
    const bool is_v = (role & DR_KV_V) != 0u;
    const bool is_q = (role & (DR_Q0 | DR_Q1)) != 0u;
    const uint32_t ocb = is_q ? CB_Q : CB_O16;

    cb_wait_front(CB_IN0, D_T);
    tile_regs_acquire();
    // ct = 2, K = 32 -> DST[0..1]
    stream_mm_w(CB_IN0, 0, D_T, 2, 0);
    cb_wait_front(CB_ROUT, 1);
    load(CB_ROUT, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 2, 1);
    if (is_v) {
        tile_regs_commit();
        cb_pop_front(CB_IN0, D_T);
        cb_pop_front(CB_ROUT, 1);
        tile_regs_wait();
        for (uint32_t d = 0; d < DH_T; ++d) {
            cb_reserve_back(CB_O16, 1);
            pack_to(d, CB_O16, 0);
            cb_push_back(CB_O16, 1);
        }
        tile_regs_release();
        return;
    }

    // Q or K: stash raw [0..1] in CB_Q (bf16 FPU), compute sum(x^2) & rstd in CB_IR (fp32 FPU), then QK-norm + RoPE!
    tile_regs_commit();
    cb_pop_front(CB_IN0, D_T);
    cb_pop_front(CB_ROUT, 1);

    cb_reserve_back(CB_Q, DH_T);
    tile_regs_wait();
    pack_reconfig_data_format(CB_Q);
    pack_tile<true>(0, CB_Q, 0);
    pack_tile<true>(1, CB_Q, 1);
    tile_regs_release();
    cb_push_back(CB_Q, DH_T);
    cb_wait_front(CB_Q, DH_T);

    // Compute x^2 sum into CB_IR[0] (fp32 FPU!)
    tile_regs_acquire();
    mul_acc_init(CB_Q, CB_Q);
    mul_acc(CB_Q, CB_Q, 0, 0, 0);
    mul_acc(CB_Q, CB_Q, 1, 1, 0);
    tile_regs_commit();
    cb_reserve_back(CB_IR, 1);
    tile_regs_wait();
    pack_to(0, CB_IR, 0);
    tile_regs_release();
    cb_push_back(CB_IR, 1);
    cb_wait_front(CB_IR, 1);

    // rstd = rsqrt(sum/64 + eps) -> CB_IR[0] (fp32 FPU!)
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi3>(CB_IR, CB_CONST);
    mm_f<MathFidelity::HiFi3>(CB_IR, CB_CONST, 0, CONST_ONES, 0);
    fast_rsqrt_init();
    fast_rms_rsqrt<INV_64, EPS_RMS>(0);
    tile_regs_commit();
    cb_pop_front(CB_IR, 1);
    cb_reserve_back(CB_IR, 1);
    tile_regs_wait();
    pack_to(0, CB_IR, 0);
    tile_regs_release();
    cb_push_back(CB_IR, 1);
    cb_wait_front(CB_IR, 1);

    // Apply x * rstd * qkn_w + split-half RoPE!
    tile_regs_acquire();
    fpu_mul_init(CB_Q, CB_IR);
    fpu_mul(CB_Q, CB_IR, 0, 0, 0);
    fpu_mul(CB_Q, CB_IR, 1, 0, 1);
    reconfig_data_format_srca(CB_QKN);
    copy_init(CB_QKN);
    copy_tile(CB_QKN, aidx * DH_T + 0, 2);
    copy_tile(CB_QKN, aidx * DH_T + 1, 3);
    fmul(0, 2, 0);
    fmul(1, 3, 1);
    reconfig_data_format_srca(CB_ROPE);
    copy_init(CB_ROPE);
    copy_tile(CB_ROPE, 0, 2);  // cos0
    copy_tile(CB_ROPE, 1, 3);  // cos1
    copy_tile(CB_ROPE, 2, 4);  // sin0 (-sin)
    copy_tile(CB_ROPE, 3, 5);  // sin1 (+sin)
    fmul(0, 2, 6);
    fmul(1, 4, 7);
    fadd(6, 7, 6);  // o0
    fmul(1, 3, 7);
    fmul(0, 5, 2);
    fadd(7, 2, 7);  // o1
    tile_regs_commit();

    cb_pop_front(CB_Q, DH_T);
    cb_pop_front(CB_IR, 1);

    if (is_q) {
        cb_reserve_back(CB_Q, DH_T);
        tile_regs_wait();
        pack_reconfig_data_format(CB_Q);
        pack_tile<true>(6, CB_Q, 0);
        pack_tile<true>(7, CB_Q, 1);
        tile_regs_release();
        cb_push_back(CB_Q, DH_T);
    } else {
        tile_regs_wait();
        for (uint32_t d = 0; d < DH_T; ++d) {
            cb_reserve_back(CB_O16, 1);
            pack_to(6 + d, CB_O16, 0);
            cb_push_back(CB_O16, 1);
        }
        tile_regs_release();
    }
}

// ------------------------------------------------------------------ Single-core FlashAttention on y=0,1 (prefix + dec!)
NAT_OS void dec_attn_block_sm(uint32_t k0, uint32_t nk_pre, bool add_dec, uint32_t pt, uint32_t slot, bool single_pass) {
    const uint32_t ntot = nk_pre + (add_dec ? 1u : 0u);
    // Always reserve/push/pop full 8 tiles on CB_SS so wr_ptr == rd_ptr == cbase ALWAYS!
    cb_reserve_back(CB_SS, 8u);
    tile_regs_acquire();
    if (nk_pre > 0u) {
        mm_init_f<ATT_FID>(CB_Q, CB_PRE_KV, 1);
        for (uint32_t i = 0; i < nk_pre; ++i) {
            for (uint32_t d = 0; d < DH_T; ++d) {
                mm_f<ATT_FID>(CB_Q, CB_PRE_KV, d, (k0 + i) * DH_T + d, i);
            }
        }
    }
    if (add_dec) {
        mm_init_f<ATT_FID>(CB_Q, CB_DEC_KV, 1);
        for (uint32_t d = 0; d < DH_T; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_DEC_KV, d, d, nk_pre);
        }
    }
    add_acc_init(CB_MSK, CB_CONST);
    for (uint32_t i = 0; i < nk_pre; ++i) {
        add_acc(CB_MSK, CB_CONST, k0 + i, CONST_ZERO, i);
    }
    if (add_dec) {
        add_acc(CB_MSK, CB_CONST, pt, CONST_ZERO, nk_pre);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < ntot; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, 8u);
    cb_wait_front(CB_SS, 8u);

    // M = rowmax(S) -> ALWAYS pack at wr_ptr+0 (cb_push_back(CB_M, 1) advances wr_ptr between slot 0 and 1!)
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    tile_regs_acquire();
    for (uint32_t i = 0; i < ntot; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CONST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, slot + 1);

    // P = exp(S - M[slot])
    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    fast_exp_init();
    tile_regs_acquire();
    for (uint32_t i = 0; i < ntot; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, slot, i);
        fast_exp(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, 8u);
    cb_reserve_back(CB_SS, 8u);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < ntot; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, 8u);
    cb_wait_front(CB_SS, 8u);

    // l = rowsum(P) (or 1/rowsum if single_pass) -> ALWAYS pack at wr_ptr+0!
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, ntot)));
    UNPACK(({
        for (uint32_t i = 0; i < ntot; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CONST_ONES, 1, 1, ntot);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, ntot)));
    if (single_pass) {
        fast_recip_init();
        fast_recip(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);
    cb_wait_front(CB_PL, slot + 1);
}

NAT_OS void dec_fattn_trisc(uint32_t pt) {
    constexpr uint32_t FULL_KV_T = 2u * MAX_PT * DH_T;
    const uint32_t v_off = pt * DH_T;
    cb_wait_front(CB_Q, DH_T);
    cb_wait_front(CB_PRE_KV, FULL_KV_T);
    cb_wait_front(CB_DEC_KV, 2 * DH_T);

    if (pt <= 7u) {
        cb_reserve_back(CB_M, 2);
        cb_reserve_back(CB_PL, 2);
        dec_attn_block_sm(0, pt, true, pt, 0, true);
        // Push unused 2nd slot so wr_ptr & rd_ptr wrap cleanly to cbase!
        cb_push_back(CB_M, 1);
        cb_push_back(CB_PL, 1);

        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_SS, CB_PRE_KV, 0);
        for (uint32_t i = 0; i < pt; ++i) {
            for (uint32_t d = 0; d < DH_T; ++d) {
                mm_f<ATT_FID>(CB_SS, CB_PRE_KV, i, v_off + i * DH_T + d, d);
            }
        }
        mm_init_f<ATT_FID>(CB_SS, CB_DEC_KV, 0);
        for (uint32_t d = 0; d < DH_T; ++d) {
            mm_f<ATT_FID>(CB_SS, CB_DEC_KV, pt, DH_T + d, d);
        }
        load(CB_PL, 0, 2);
        fmul(0, 2, 0);
        fmul(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < DH_T; ++d) {
            cb_reserve_back(CB_O16, 1);
            pack_to(d, CB_O16, 0);
            cb_push_back(CB_O16, 1);
        }
        tile_regs_release();

        cb_pop_front(CB_SS, 8u);
        cb_wait_front(CB_M, 2);
        cb_wait_front(CB_PL, 2);
        cb_pop_front(CB_M, 2);
        cb_pop_front(CB_PL, 2);
    } else {
        // 2-block exact online softmax: block 0 = prefix [0..7], block 1 = prefix [8..pt-1] + decode [0]
        const uint32_t nk1_pre = pt - 8u;
        cb_reserve_back(CB_M, 2);
        cb_reserve_back(CB_PL, 2);
        dec_attn_block_sm(0, 8u, false, pt, 0, false);

        // O0 = P0 @ V0 -> CB_OP
        cb_reserve_back(CB_OP, DH_T);
        tile_regs_acquire();
        reconfig_data_format(CB_PRE_KV, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_PRE_KV, 0, DH_T, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_PRE_KV, 0, DH_T, 1, 8u)));
        UNPACK(({
            for (uint32_t i = 0; i < 8u; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_PRE_KV, i, v_off + i * DH_T, DH_T, 1, 8u);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, DH_T, 1, 8u)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OP);
        pack_tile<true>(0, CB_OP, 0);
        pack_tile<true>(1, CB_OP, 1);
        tile_regs_release();
        cb_push_back(CB_OP, DH_T);
        cb_pop_front(CB_SS, 8u);

        // Block 1: prefix [8..pt-1] + decode
        dec_attn_block_sm(8u, nk1_pre, true, pt, 1, false);

        // O1 + online merge with O0!
        cb_wait_front(CB_OP, DH_T);
        tile_regs_acquire();
        if (nk1_pre > 0u) {
            mm_init_f<ATT_FID>(CB_SS, CB_PRE_KV, 0);
            for (uint32_t i = 0; i < nk1_pre; ++i) {
                for (uint32_t d = 0; d < DH_T; ++d) {
                    mm_f<ATT_FID>(CB_SS, CB_PRE_KV, i, v_off + (8u + i) * DH_T + d, d);
                }
            }
        }
        mm_init_f<ATT_FID>(CB_SS, CB_DEC_KV, 0);
        for (uint32_t d = 0; d < DH_T; ++d) {
            mm_f<ATT_FID>(CB_SS, CB_DEC_KV, nk1_pre, DH_T + d, d);
        }
        reconfig_data_format(CB_CONST, CB_M);
        add_bcast_cols_init(CB_CONST, CB_M);
        add_tiles_bcast_cols(CB_CONST, CB_M, CONST_ZERO, 0, 2);  // m0
        add_tiles_bcast_cols(CB_CONST, CB_M, CONST_ZERO, 1, 3);  // m1
        fmax(2, 3, 4);                                           // m_tot
        fsub(2, 4, 2);
        fsub(3, 4, 3);
        fast_exp_init();
        fast_exp(2);  // e0
        fast_exp(3);  // e1
        load(CB_PL, 0, 4);
        load(CB_PL, 1, 5);
        fmul(4, 2, 4);
        fmul(5, 3, 5);
        fadd(4, 5, 4);
        fast_recip_init();
        fast_recip(4);  // 1/l_tot
        fmul(2, 4, 2);  // w0
        fmul(3, 4, 3);  // w1
        load(CB_OP, 0, 5);
        load(CB_OP, 1, 6);
        fmul(0, 3, 0);
        fmul(1, 3, 1);
        fmul(5, 2, 5);
        fmul(6, 2, 6);
        fadd(0, 5, 0);
        fadd(1, 6, 1);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < DH_T; ++d) {
            cb_reserve_back(CB_O16, 1);
            pack_to(d, CB_O16, 0);
            cb_push_back(CB_O16, 1);
        }
        tile_regs_release();

        cb_pop_front(CB_OP, DH_T);
        cb_pop_front(CB_SS, 8u);
        cb_pop_front(CB_M, 2);
        cb_pop_front(CB_PL, 2);
    }

    cb_pop_front(CB_Q, DH_T);
    cb_pop_front(CB_PRE_KV, FULL_KV_T);
    cb_pop_front(CB_DEC_KV, 2 * DH_T);
}

// ------------------------------------------------------------------ out_proj (K=16 split) + Owner Residual 1 + FFN x_g
NAT_OS void out_proj_trisc(bool is_owner, uint32_t layer) {
    cb_wait_front(CB_IN0, D_T);
    if (is_owner) {
        cb_wait_front(CB_XRES, 1);
        tile_regs_acquire();
        load(CB_XRES, 0, 0);
        stream_mm_w(CB_IN0, 0, 16, 1, 0);
        // Wait for peer (ci, y+4)'s partial in CB_RED[0]
        cb_wait_front(CB_RED, 8);
        load(CB_RED, 0, 1);
        fadd(0, 1, 0);  // exact fp32 x_mid in DST[0]!
        load(CB_GAMMA, 2 * layer + 1, 1);  // ffn_norm_w
        fmul(0, 1, 2);                     // x_mid_g
        fmul(0, 0, 3);                     // x_mid_sq
        tile_regs_commit();
        cb_pop_front(CB_IN0, D_T);
        cb_pop_front(CB_XRES, 1);
        cb_pop_front(CB_RED, 8);
        cb_reserve_back(CB_XRES, 1);
        cb_reserve_back(CB_O16, 1);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        pack_to(2, CB_O16, 0);
        pack_to(3, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
        cb_push_back(CB_O16, 1);
        cb_push_back(CB_O32, 1);
    } else {
        tile_regs_acquire();
        stream_mm_w(CB_IN0, 16, 16, 1, 0);
        tile_regs_commit();
        cb_pop_front(CB_IN0, D_T);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);
    }
}

// ------------------------------------------------------------------ SwiGLU MLP: w_gu (2 or 3 pairs -> 1-by-1 CB_O16)
NAT_OS void w_gu_trisc(uint32_t mp) {
    cb_wait_front(CB_IN0, D_T);
    for (uint32_t j = 0; j < mp; ++j) {
        tile_regs_acquire();
        stream_mm_w(CB_IN0, 0, D_T, 2, 0);  // DST[0]=up, DST[1]=gate
        if (j == 0) {
            cb_wait_front(CB_ROUT, 1);
        }
        load(CB_ROUT, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        fast_silu_init();
        fast_silu(1);
        fmul(0, 1, 0);  // silu(gate) * up
        tile_regs_commit();
        cb_reserve_back(CB_O16, 1);
        tile_regs_wait();
        pack_to(0, CB_O16, 0);
        tile_regs_release();
        cb_push_back(CB_O16, 1);
    }
    cb_pop_front(CB_IN0, D_T);
    cb_pop_front(CB_ROUT, 1);
}

// ------------------------------------------------------------------ SwiGLU MLP: w_down (ct=4 -> 1-by-1 CB_O32) + Owner reduce
NAT_OS void w_down_trisc(bool is_owner, uint32_t row_h, uint32_t next_gamma_idx) {
    cb_wait_front(CB_HG, 24);
    tile_regs_acquire();
    stream_mm_w(CB_HG, 0, row_h, 4, 0);  // DST[0..3] = 4 fp32 partials for Owners 0..3 in this col!
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t oy = 0; oy < 4; ++oy) {
        cb_reserve_back(CB_O32, 1);
        pack_to(oy, CB_O32, 0);
        cb_push_back(CB_O32, 1);
    }
    tile_regs_release();
    cb_pop_front(CB_HG, 24);

    if (is_owner) {
        cb_wait_front(CB_RED, 8);
        cb_wait_front(CB_XRES, 1);
        tile_regs_acquire();
        load(CB_XRES, 0, 0);
        reconfig_data_format_srca(CB_RED);
        copy_init(CB_RED);
        add_binary_tile_init();
        for (uint32_t i = 0; i < 8; ++i) {
            copy_tile(CB_RED, i, 1);
            add_binary_tile(0, 1, 0);
        }
        load(CB_GAMMA, next_gamma_idx, 1);
        fmul(0, 1, 2);  // next x_g
        fmul(0, 0, 3);  // next x_sq
        tile_regs_commit();
        cb_pop_front(CB_RED, 8);
        cb_pop_front(CB_XRES, 1);
        cb_reserve_back(CB_XRES, 1);
        cb_reserve_back(CB_O16, 1);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        pack_to(2, CB_O16, 0);
        pack_to(3, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
        cb_push_back(CB_O16, 1);
        cb_push_back(CB_O32, 1);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t y = get_arg_val<uint32_t>(DA_Y);
    const uint32_t role = get_arg_val<uint32_t>(DA_ROLE);
    const uint32_t lm_tiles = get_arg_val<uint32_t>(DA_LM_TILES);

    const bool is_main = (role & DR_MAIN) != 0u;
    const bool is_owner = (role & DR_OWNER) != 0u;
    const bool is_h0 = (role & DR_H0) != 0u;
    if (!is_main && !is_h0) {
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W, CB_O16);
    cb_wait_front(CB_CONST, N_CONSTS);

    // Read runtime [pt, max_steps] pushed by BRISC in CB_SYNC after boot()!
    cb_wait_front(CB_SYNC, 1);
    UNPACK(invalidate_l1_cache());
    const uint32_t pt = read_tile_value(CB_SYNC, 0, DS_CTRL * 4u + 1u);
    const uint32_t max_steps = read_tile_value(CB_SYNC, 0, DS_CTRL * 4u + 2u);
    cb_pop_front(CB_SYNC, 1);

    const uint32_t n_decode = (max_steps > 0u) ? (max_steps - 1u) : 0u;

    if (is_h0) {
        for (uint32_t s = 0u; s < n_decode; ++s) {
            for (uint32_t l = 0u; l < N_LAYERS; ++l) {
                h0_rms_trisc();  // op_norm
                h0_rms_trisc();  // ffn_norm
            }
            h0_rms_trisc();  // final embedding_norm
        }
        cb_pop_front(CB_CONST, N_CONSTS);
        return;
    }

    // Main cores: wait for resident boot tables if decoding
    if (n_decode > 0u && is_owner) {
        cb_wait_front(CB_GAMMA, 33);
        cb_wait_front(CB_CW, N_CONV);
        if (role & (DR_Q0 | DR_Q1 | DR_KV_K)) {
            cb_wait_front(CB_QKN, N_FULL * DH_T);
        }
    }

    // Step 0: initial lm_head on PREFIX OUT_HIDDEN -> tok_0
    if (max_steps > 0u) {
        lm_head_trisc(lm_tiles);
    }

    const uint32_t mp = mlp_pairs_for_y(y);
    const uint32_t row_h = row_h_tiles_for_y(y);
    const bool has_rope = (role & (DR_Q0 | DR_Q1 | DR_KV_K)) != 0u;
    const bool is_q = (role & (DR_Q0 | DR_Q1)) != 0u;

    for (uint32_t s = 0u; s < n_decode; ++s) {
        if (has_rope) {
            cb_wait_front(CB_ROPE, 4);
        }
        if (is_q) {
            cb_wait_front(CB_MSK, MAX_PT + 1u);
        }
        if (is_owner) {
            // Load initial token embed into CB_XRES and emit Layer 0 (x_g, x_sq) -> H0!
            cb_wait_front(CB_EMB, 1);
            tile_regs_acquire();
            load(CB_EMB, 0, 0);
            tile_regs_commit();
            cb_pop_front(CB_EMB, 1);
            cb_reserve_back(CB_XRES, 1);
            tile_regs_wait();
            pack_to(0, CB_XRES, 0);
            tile_regs_release();
            cb_push_back(CB_XRES, 1);
            owner_pack_xg_sq_from_xres(0);
        }

        uint32_t cidx = 0u, aidx = 0u;
        for (uint32_t l = 0u; l < N_LAYERS; ++l) {
            const bool full = is_full_layer(l);
            if (is_owner) {
                if (!full) {
                    shortconv_trisc(cidx);
                    ++cidx;
                } else {
                    qkv_trisc(role, aidx);
                    if (is_q) {
                        dec_fattn_trisc(pt);
                    }
                    ++aidx;
                }
            }
            out_proj_trisc(is_owner, l);
            w_gu_trisc(mp);
            const uint32_t next_g = (l + 1u < N_LAYERS) ? (2u * (l + 1u)) : (2u * N_LAYERS);
            w_down_trisc(is_owner, row_h, next_g);
        }

        // Discard final residual in CB_XRES before next step
        if (is_owner) {
            cb_wait_front(CB_XRES, 1);
            cb_pop_front(CB_XRES, 1);
        }
        if (has_rope) {
            cb_pop_front(CB_ROPE, 4);
        }
        if (is_q) {
            cb_pop_front(CB_MSK, MAX_PT + 1u);
        }

        lm_head_trisc(lm_tiles);
    }

    if (n_decode > 0u && is_owner) {
        cb_pop_front(CB_GAMMA, 33);
        cb_pop_front(CB_CW, N_CONV);
        if (has_rope) {
            cb_pop_front(CB_QKN, N_FULL * DH_T);
        }
    }
    cb_pop_front(CB_CONST, N_CONSTS);
}
