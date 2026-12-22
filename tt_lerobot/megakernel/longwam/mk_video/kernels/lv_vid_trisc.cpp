// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL & LW_VIDEO_IMAGINE) TRISC:
//   - OP_MM Case A & Case B with r_cnt in {1, 2} (handles M_T = 1, 5, 7, AND 13!), HiFi2/HiFi3,
//     fused bias + Horner GELU-tanh + fp32 gated residual OR fp32 Euler step!
//   - OP_NORM: exact fp32 LayerNorm(3072) + mod/affine AND WanRMSNorm(3072) + Half-Split 3D RoPE (multi-head tg=8,12!)
//   - OP_ATTN: 24-head exact 1-pass fp32-softmax SDPA for KV_MT in {5, 13, 20}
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
#include "lv_vid_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void lw_gelu_fast() {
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
inline void lw_gelu_fast_init() {}
}  // namespace ckernel::sfpu
#endif

using namespace lw;
using namespace lvv;

namespace {

constexpr uint32_t NORM_EPS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D = get_compile_time_arg_val(CT_INV_D);

#ifdef LW_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(LW_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef LW_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(LW_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::lw_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, lw_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

// 2-column block matmul for 1 row tile -> DST[dst_base .. dst_base+1]
LW_HOT void mm_pair_piece_at(uint32_t wcb, uint32_t in0_base, uint32_t piece, uint32_t dst_base) {
    reconfig_data_format(wcb, CB_IN0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, wcb, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, wcb, 0, 2, 1, piece)));
    for (uint32_t k = 0; k < piece; ++k) {
        UNPACK((llk_unpack_AB_matmul(CB_IN0, wcb, in0_base + k, 2 * k, 2, 1, piece)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(dst_base, 2, 1)));
    }
}

LW_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
LW_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
LW_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
LW_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
LW_NOINL void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
LW_NOINL void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
LW_NOINL void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile(a); }
LW_NOINL void fexp(uint32_t a) { exp_tile_init<false>(); exp_tile<false>(a); }
LW_NOINL void frecip(uint32_t a) { recip_tile_init(); recip_tile(a); }
LW_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, flags, kt, np, a0, a1, A;
};

LW_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_N; ++i) f[i] = read_tile_value(CB_OPD, 0, i);
    cb_pop_front(CB_OPD, 1);
}

// ------------------------------------------------------------------ OP_CAST_16_32 / OP_CAST_32_16
LW_HOT void run_cast(const TOp& o, bool to_fp32) {
    const uint32_t n = o.np;  // <= 16 tiles
    if (n == 0) return;
    if (to_fp32) {
        cb_point(CB_X16, o.A + NM_X16, n, T16);
        cb_point(CB_O32, o.A + NM_O32, n, T32);
        cb_wait_front(CB_X16, n);
        cb_reserve_back(CB_O32, n);
        for (uint32_t i0 = 0; i0 < n; i0 += 4) {
            const uint32_t cnt = (i0 + 4 <= n) ? 4 : (n - i0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < cnt; ++j) load(CB_X16, i0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) pack_to(j, CB_O32, i0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_O32, n);
        cb_pop_front(CB_X16, n);
    } else {
        cb_point(CB_X32, o.A + NM_X32, n, T32);
        cb_point(CB_O16, o.A + NM_O16, n, T16);
        cb_wait_front(CB_X32, n);
        cb_reserve_back(CB_O16, n);
        for (uint32_t i0 = 0; i0 < n; i0 += 4) {
            const uint32_t cnt = (i0 + 4 <= n) ? 4 : (n - i0);
            tile_regs_acquire();
            for (uint32_t j = 0; j < cnt; ++j) load(CB_X32, i0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) pack_to(j, CB_O16, i0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_O16, n);
        cb_pop_front(CB_X32, n);
    }
}

// ------------------------------------------------------------------ OP_MM (r_cnt in {1, 2})
LW_HOT void run_mm(const TOp& o) {
    if (o.np == 0) return;
    const uint32_t r_cnt = o.a0;  // 1 or 2
    const bool largek = (o.flags & MF_LARGEK) != 0;
    const bool wbf16 = (o.flags & MF_WBF16) != 0;
    const bool do_gelu = (o.flags & MF_GELU) != 0;
    const bool has_bias = (o.flags & MF_HAS_BIAS) != 0;
    const bool has_euler = (o.flags & MF_EULER) != 0;
    const bool has_res = (o.flags & (MF_RES_ADD | MF_RES_GATE | MF_EULER)) != 0;
    const bool has_gate = (o.flags & MF_RES_GATE) != 0;
    const bool out_fp32 = has_res || ((o.flags & MF_OUT_FP32) != 0);
    const uint32_t piece = (o.kt < PIECE) ? o.kt : PIECE;
    const uint32_t nq = o.kt / piece;
    const uint32_t wcb = wbf16 ? CB_W16 : CB_W8;
    const uint32_t wt_bytes = wbf16 ? T16 : T8;
    const uint32_t pt = 2 * piece;

    if (!largek) {
        cb_point(CB_IN0, o.A + MMA_IN0, r_cnt * o.kt, T16);
        cb_point(wcb, o.A + MMA_W, W_SLOTS * pt, wt_bytes);
        const uint32_t s16_n = (has_bias ? 2 : 0) + (has_gate ? 2 : 0);
        if (s16_n > 0) cb_point(CB_S16, o.A + MMA_S16, 4, T16);
        if (has_res) cb_point(CB_S32, o.A + MMA_S32, r_cnt * 2, T32);
        if (out_fp32) cb_point(CB_O32, o.A + MMA_O32, r_cnt * 2, T32);
        else cb_point(CB_O16, o.A + MMA_O16, r_cnt * 2, T16);

        cb_wait_front(CB_IN0, r_cnt * o.kt);
        for (uint32_t p = 0; p < o.np; ++p) {
            tile_regs_acquire();
            for (uint32_t q = 0; q < nq; ++q) {
                cb_wait_front(wcb, pt);
                mm_pair_piece_at(wcb, q * piece, piece, 0);
                if (r_cnt == 2) {
                    mm_pair_piece_at(wcb, o.kt + q * piece, piece, 2);
                }
                cb_pop_front(wcb, pt);
            }
            if (s16_n > 0) cb_wait_front(CB_S16, s16_n);
            if (has_res) cb_wait_front(CB_S32, r_cnt * 2);
            uint32_t s16_idx = 0;
            if (has_bias) {
                load(CB_S16, 0, 4);
                load(CB_S16, 1, 5);
                fadd(0, 4, 0);
                fadd(1, 5, 1);
                if (r_cnt == 2) {
                    fadd(2, 4, 2);
                    fadd(3, 5, 3);
                }
                s16_idx += 2;
            }
            if (do_gelu) {
                fast_gelu_init();
                fast_gelu(0);
                fast_gelu(1);
                if (r_cnt == 2) {
                    fast_gelu(2);
                    fast_gelu(3);
                }
            }
            if (has_gate) {
                load(CB_S16, s16_idx + 0, 4);
                load(CB_S16, s16_idx + 1, 5);
                fmul(0, 4, 0);
                fmul(1, 5, 1);
                if (r_cnt == 2) {
                    fmul(2, 4, 2);
                    fmul(3, 5, 3);
                }
            }
            if (has_euler) {
                fscale(0, o.a1);
                fscale(1, o.a1);
                if (r_cnt == 2) {
                    fscale(2, o.a1);
                    fscale(3, o.a1);
                }
            }
            if (has_res) {
                for (uint32_t i = 0; i < r_cnt * 2; ++i) {
                    load(CB_S32, i, 4 + i);
                    fadd(i, 4 + i, i);
                }
            }
            tile_regs_commit();
            if (s16_n > 0) cb_pop_front(CB_S16, s16_n);
            if (has_res) cb_pop_front(CB_S32, r_cnt * 2);

            const uint32_t ocb = out_fp32 ? CB_O32 : CB_O16;
            cb_reserve_back(ocb, r_cnt * 2);
            tile_regs_wait();
            for (uint32_t i = 0; i < r_cnt * 2; ++i) pack_to(i, ocb, i);
            tile_regs_release();
            cb_push_back(ocb, r_cnt * 2);
        }
        cb_pop_front(CB_IN0, r_cnt * o.kt);
    } else {
        // Case B: K_t = 448, q outer, p inner, r_cnt in {1, 2}, L1 fp32 ping-pong partials!
        const uint32_t nt_out = 2 * o.np;
        const uint32_t tot_out = r_cnt * nt_out;
        const uint32_t in_blk = r_cnt * piece;
        cb_point(CB_IN0, o.A + MMB_IN0, IN0_SLOTS * in_blk, T16);
        cb_point(wcb, o.A + MMB_W, W_SLOTS * pt, wt_bytes);
        cb_point(CB_PART, o.A + MMB_PART, 2 * tot_out, T32);
        cb_point(CB_S16, o.A + MMB_S16, 2 * nt_out, T16);
        cb_point(CB_S32, o.A + MMB_S32, tot_out, T32);
        cb_point(CB_O32, o.A + MMB_O32, tot_out, T32);

        cb_wait_front(CB_S16, 2 * nt_out);
        cb_wait_front(CB_S32, tot_out);

        for (uint32_t q = 0; q < nq; ++q) {
            cb_wait_front(CB_IN0, in_blk);
            const bool is_first = (q == 0);
            const bool is_last = (q + 1 == nq);
            if (!is_first) cb_wait_front(CB_PART, tot_out);
            if (!is_last) cb_reserve_back(CB_PART, tot_out);
            else cb_reserve_back(CB_O32, tot_out);

            for (uint32_t p = 0; p < o.np; ++p) {
                cb_wait_front(wcb, pt);
                tile_regs_acquire();
                mm_pair_piece_at(wcb, 0, piece, 0);
                if (r_cnt == 2) {
                    mm_pair_piece_at(wcb, piece, piece, 2);
                }
                cb_pop_front(wcb, pt);

                if (!is_first) {
                    load(CB_PART, 2 * p + 0, 4);
                    load(CB_PART, 2 * p + 1, 5);
                    fadd(0, 4, 0);
                    fadd(1, 5, 1);
                    if (r_cnt == 2) {
                        load(CB_PART, nt_out + 2 * p + 0, 6);
                        load(CB_PART, nt_out + 2 * p + 1, 7);
                        fadd(2, 6, 2);
                        fadd(3, 7, 3);
                    }
                }
                if (is_last) {
                    load(CB_S16, 2 * p + 0, 4);
                    load(CB_S16, 2 * p + 1, 5);
                    fadd(0, 4, 0);
                    fadd(1, 5, 1);
                    if (r_cnt == 2) {
                        fadd(2, 4, 2);
                        fadd(3, 5, 3);
                    }
                    load(CB_S16, nt_out + 2 * p + 0, 4);
                    load(CB_S16, nt_out + 2 * p + 1, 5);
                    fmul(0, 4, 0);
                    fmul(1, 5, 1);
                    if (r_cnt == 2) {
                        fmul(2, 4, 2);
                        fmul(3, 5, 3);
                    }
                    load(CB_S32, 2 * p + 0, 4);
                    load(CB_S32, 2 * p + 1, 5);
                    fadd(0, 4, 0);
                    fadd(1, 5, 1);
                    if (r_cnt == 2) {
                        load(CB_S32, nt_out + 2 * p + 0, 6);
                        load(CB_S32, nt_out + 2 * p + 1, 7);
                        fadd(2, 6, 2);
                        fadd(3, 7, 3);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                const uint32_t dcb = is_last ? CB_O32 : CB_PART;
                pack_to(0, dcb, 2 * p + 0);
                pack_to(1, dcb, 2 * p + 1);
                if (r_cnt == 2) {
                    pack_to(2, dcb, nt_out + 2 * p + 0);
                    pack_to(3, dcb, nt_out + 2 * p + 1);
                }
                tile_regs_release();
            }
            if (!is_first) cb_pop_front(CB_PART, tot_out);
            if (!is_last) cb_push_back(CB_PART, tot_out);
            else cb_push_back(CB_O32, tot_out);
            cb_pop_front(CB_IN0, in_blk);
        }
        cb_pop_front(CB_S16, 2 * nt_out);
        cb_pop_front(CB_S32, tot_out);
    }
}

// ------------------------------------------------------------------ OP_NORM (tg in {6, 8, 12}, multi-head RoPE!)
LW_HOT void run_norm(const TOp& o) {
    const bool is_rms = (o.flags & NF_RMS) != 0;
    const bool is_rope = (o.flags & NF_ROPE) != 0;
    const bool in_fp32 = (o.flags & NF_IN_FP32) != 0;
    const bool is_aff = (o.flags & NF_AFFINE) != 0;
    const uint32_t tg = o.np;       // 6, 8, or 12
    const bool is_leader = (o.a0 != 0);
    const uint32_t ng = o.a1;       // 16, 12, or 8
    const uint32_t n_stat = is_rms ? 1 : 2;
    const uint32_t s16_cnt = tg + (is_aff ? tg : 0) + (is_rope ? 4 : 0);

    const uint32_t xcb = in_fp32 ? CB_X32 : CB_X16;
    if (in_fp32) cb_point(CB_X32, o.A + NM_X32, tg, T32);
    else cb_point(CB_X16, o.A + NM_X16, tg, T16);
    cb_point(CB_S16, o.A + NM_S16, s16_cnt, T16);
    cb_point(CB_O32, o.A + NM_O32, n_stat, T32);
    cb_point(CB_MR, o.A + NM_MR, n_stat, T32);
    cb_point(CB_O16, o.A + NM_O16, tg, T16);

    cb_wait_front(xcb, tg);
    cb_wait_front(CB_S16, s16_cnt);

    cb_reserve_back(CB_O32, n_stat);
    tile_regs_acquire();
    for (uint32_t i = 0; i < tg; ++i) {
        if (is_rms) {
            load(xcb, i, 2);
            if (i == 0) {
                fmul(2, 2, 0);
            } else {
                fmul(2, 2, 3);
                fadd(0, 3, 0);
            }
        } else {
            if (i == 0) {
                load(xcb, 0, 0);
                fmul(0, 0, 1);
            } else {
                load(xcb, i, 2);
                fmul(2, 2, 3);
                fadd(0, 2, 0);
                fadd(1, 3, 1);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t s = 0; s < n_stat; ++s) pack_to(s, CB_O32, s);
    tile_regs_release();
    cb_push_back(CB_O32, n_stat);

    if (is_leader) {
        cb_point(CB_STAT, o.A + NM_STAT, ng * n_stat, T32);
        cb_point(CB_TOT, o.A + NM_TOT, n_stat, T32);
        cb_wait_front(CB_STAT, ng * n_stat);
        cb_reserve_back(CB_TOT, n_stat);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
        for (uint32_t g = 0; g < ng; ++g) {
            for (uint32_t s = 0; s < n_stat; ++s) {
                mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, g * n_stat + s, CST_ONES, s);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t s = 0; s < n_stat; ++s) pack_to(s, CB_TOT, s);
        tile_regs_release();
        cb_push_back(CB_TOT, n_stat);
        cb_pop_front(CB_STAT, ng * n_stat);

        cb_wait_front(CB_TOT, n_stat);
        cb_reserve_back(CB_O32, n_stat);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST);
        if (is_rms) {
            mm_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST, 0, CST_IDENT, 0);
            fscale(0, INV_D);
            faddc(0, NORM_EPS);
            frsqrt(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_O32, 0);
            tile_regs_release();
        } else {
            mm_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST, 0, CST_IDENT, 0);
            mm_f<MathFidelity::HiFi4>(CB_TOT, CB_CONST, 1, CST_IDENT, 1);
            fscale(0, INV_D);
            fscale(1, INV_D);
            fmul(0, 0, 2);
            fsub(1, 2, 1);
            faddc(1, NORM_EPS);
            frsqrt(1);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_O32, 0);
            pack_to(1, CB_O32, 1);
            tile_regs_release();
        }
        cb_push_back(CB_O32, n_stat);
        cb_pop_front(CB_TOT, n_stat);
    }

    cb_wait_front(CB_MR, n_stat);
    cb_reserve_back(CB_O16, tg);
    if (is_rope) {
        // tg is a multiple of 4 (8 = 2 heads, 12 = 3 heads); cos[0..1] at S16[tg..tg+1], sin[0..1] at S16[tg+2..tg+3]!
        const uint32_t n_hloc = tg >> 2;
        for (uint32_t hl = 0; hl < n_hloc; ++hl) {
            const uint32_t hb = hl * 4;
            for (uint32_t j = 0; j < 2; ++j) {
                tile_regs_acquire();
                load(xcb, hb + j, 0);           // e
                load(xcb, hb + j + 2, 1);       // o
                load(CB_MR, 0, 2);              // rstd
                load(CB_S16, hb + j, 3);        // norm_w[e]
                load(CB_S16, hb + j + 2, 4);    // norm_w[o]
                fmul(0, 2, 0); fmul(0, 3, 0);
                fmul(1, 2, 1); fmul(1, 4, 1);
                load(CB_S16, tg + j, 5);        // cos[j]
                load(CB_S16, tg + 2 + j, 6);    // sin[j]
                fmul(0, 5, 2);
                fmul(1, 6, 3);
                fsub(2, 3, 2);                  // e' = e*cos - o*sin
                fmul(0, 6, 4);
                fmul(1, 5, 7);
                fadd(4, 7, 4);                  // o' = e*sin + o*cos
                tile_regs_commit();
                tile_regs_wait();
                pack_to(2, CB_O16, hb + j);
                pack_to(4, CB_O16, hb + j + 2);
                tile_regs_release();
            }
        }
    } else {
        for (uint32_t i = 0; i < tg; ++i) {
            tile_regs_acquire();
            load(xcb, i, 0);
            if (is_rms) {
                load(CB_MR, 0, 1);
                load(CB_S16, i, 2);
                fmul(0, 1, 0);
                fmul(0, 2, 0);
            } else {
                load(CB_MR, 0, 1);
                load(CB_MR, 1, 2);
                load(CB_S16, i, 3);
                load(CB_S16, tg + i, 4);
                fsub(0, 1, 0);
                fmul(0, 2, 0);
                fmul(0, 3, 0);
                fadd(0, 4, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_O16, i);
            tile_regs_release();
        }
    }
    cb_push_back(CB_O16, tg);
    cb_pop_front(CB_MR, n_stat);
    cb_pop_front(CB_S16, s16_cnt);
    cb_pop_front(xcb, tg);
}

// ------------------------------------------------------------------ OP_ATTN (KV_MT <= 20, exact 1-pass fp32 softmax!)
LW_HOT void run_attn(const TOp& o) {
    const uint32_t n_items = o.np;
    if (n_items == 0) return;
    const uint32_t kv_mt = o.a0;  // 5, 13, or 20
    cb_point(CB_Q, o.A + AT_Q, 4, T16);
    cb_point(CB_K, o.A + AT_K, kv_mt * 4, T16);
    cb_point(CB_V, o.A + AT_V, kv_mt * 4, T16);
    cb_point(CB_MSK, o.A + AT_MSK, kv_mt, T16);
    cb_point(CB_SC, o.A + AT_SC, kv_mt, T16);
    cb_point(CB_M, o.A + AT_M, 1, T16);
    cb_point(CB_MF, o.A + AT_MF, 1, T32);
    cb_point(CB_PF, o.A + AT_PF, kv_mt, T32);
    cb_point(CB_O16, o.A + AT_O16, 4, T16);

    for (uint32_t it = 0; it < n_items; ++it) {
        cb_wait_front(CB_Q, 4);
        cb_wait_front(CB_K, kv_mt * 4);
        cb_wait_front(CB_MSK, kv_mt);

        // 1) Scores: S[kt] = Q @ K[kt]^T + MSK[kt] (in chunks of 4 tiles -> DST[0..3] + DST[7])
        cb_reserve_back(CB_SC, kv_mt);
        for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 4) {
            const uint32_t cnt = (kt0 + 4 <= kv_mt) ? 4 : (kv_mt - kt0);
            tile_regs_acquire();
            mm_init_f<ATT_FID>(CB_Q, CB_K, 1);
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t kt = kt0 + j;
                for (uint32_t d = 0; d < 4; ++d) {
                    mm_f<ATT_FID>(CB_Q, CB_K, d, kt * 4 + d, j);
                }
            }
            for (uint32_t j = 0; j < cnt; ++j) {
                load(CB_MSK, kt0 + j, 7);
                fadd(j, 7, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) pack_to(j, CB_SC, kt0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_SC, kv_mt);
        cb_pop_front(CB_Q, 4);
        cb_pop_front(CB_K, kv_mt * 4);
        cb_pop_front(CB_MSK, kv_mt);

        // 2) Exact row max -> CB_M -> broadcast col 0 -> CB_MF (fp32)
        cb_wait_front(CB_SC, kv_mt);
        cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        reconfig_data_format(CB_SC, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
        for (uint32_t kt = 0; kt < kv_mt; ++kt) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, kt, CST_ONES, 0);
        }
        reduce_uninit();
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_M, 0);
        tile_regs_release();
        cb_push_back(CB_M, 1);

        cb_wait_front(CB_M, 1);
        cb_reserve_back(CB_MF, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 1);
        mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, CST_E0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_MF, 0);
        tile_regs_release();
        cb_push_back(CB_MF, 1);
        cb_pop_front(CB_M, 1);

        // 3) P_u[kt] = exp(S[kt] - m) -> CB_PF[0..kv_mt-1] (chunks of 4)
        cb_wait_front(CB_MF, 1);
        cb_reserve_back(CB_PF, kv_mt);
        for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 4) {
            const uint32_t cnt = (kt0 + 4 <= kv_mt) ? 4 : (kv_mt - kt0);
            tile_regs_acquire();
            load(CB_MF, 0, 7);
            for (uint32_t j = 0; j < cnt; ++j) {
                load(CB_SC, kt0 + j, j);
                fsub(j, 7, j);
                fexp(j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) pack_to(j, CB_PF, kt0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_PF, kv_mt);
        cb_pop_front(CB_MF, 1);
        cb_pop_front(CB_SC, kv_mt);

        // 4) inv_l = recip(sum_kt P_u[kt] @ CST_ONES) -> CB_MF
        cb_wait_front(CB_PF, kv_mt);
        cb_reserve_back(CB_MF, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
        for (uint32_t kt = 0; kt < kv_mt; ++kt) {
            mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, CST_ONES, 0);
        }
        frecip(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_MF, 0);
        tile_regs_release();
        cb_push_back(CB_MF, 1);

        // 5) P[kt] = P_u[kt] * inv_l -> CB_SC[0..kv_mt-1] (chunks of 4)
        cb_wait_front(CB_MF, 1);
        cb_reserve_back(CB_SC, kv_mt);
        for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 4) {
            const uint32_t cnt = (kt0 + 4 <= kv_mt) ? 4 : (kv_mt - kt0);
            tile_regs_acquire();
            load(CB_MF, 0, 7);
            for (uint32_t j = 0; j < cnt; ++j) {
                load(CB_PF, kt0 + j, j);
                fmul(j, 7, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; ++j) pack_to(j, CB_SC, kt0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_SC, kv_mt);
        cb_pop_front(CB_MF, 1);
        cb_pop_front(CB_PF, kv_mt);

        // 6) O[0..3] = sum_kt P[kt] @ V[kt, 0..3] -> CB_O16[0..3]
        cb_wait_front(CB_SC, kv_mt);
        cb_wait_front(CB_V, kv_mt * 4);
        cb_reserve_back(CB_O16, 4);
        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_SC, CB_V);
        for (uint32_t kt = 0; kt < kv_mt; ++kt) {
            for (uint32_t d = 0; d < 4; ++d) {
                mm_f<ATT_FID>(CB_SC, CB_V, kt, kt * 4 + d, d);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) pack_to(d, CB_O16, d);
        tile_regs_release();
        cb_push_back(CB_O16, 4);
        cb_pop_front(CB_V, kv_mt * 4);
        cb_pop_front(CB_SC, kv_mt);
    }
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);

    while (true) {
        TOp o;
        read_opd(o);
        if (o.kind == OP_DONE) break;
        switch (o.kind) {
            case OP_CAST_16_32: run_cast(o, true); break;
            case OP_CAST_32_16: run_cast(o, false); break;
            case OP_MM: run_mm(o); break;
            case OP_NORM: run_norm(o); break;
            case OP_ATTN: run_attn(o); break;
            default: break;
        }
    }
}
