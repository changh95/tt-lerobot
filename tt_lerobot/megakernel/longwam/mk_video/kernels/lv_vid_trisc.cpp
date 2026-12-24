// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL & LW_VIDEO_IMAGINE) TRISC — Dual-Group 88-Core + 22 Weight Feeders!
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
#include "api/compute/transpose_dest.h"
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
constexpr MathFidelity FAST_FID =
    (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi) ? MathFidelity::LoFi : MM_FID;
#ifdef LW_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(LW_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity ATT_FAST =
    (ATT_FID == MathFidelity::HiFi2 || ATT_FID == MathFidelity::LoFi) ? MathFidelity::LoFi : ATT_FID;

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

ALWI void mul_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}

ALWI void load_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}
LW_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    load_init(cb);
    copy_tile(cb, tile, dst);
}
LW_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
LW_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
LW_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
LW_NOINL void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
LW_NOINL void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
LW_NOINL void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile(a); }
LW_NOINL void frecip(uint32_t a) { recip_tile_init(); recip_tile(a); }
LW_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, flags, kt, np, a0, a1, a2, a3, A;
};

LW_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_N; ++i) f[i] = read_tile_value(CB_OPD, 0, i);
    cb_pop_front(CB_OPD, 1);
}

LW_OS void run_cast(const TOp& o, bool to_fp32) {
    const uint32_t n = o.np;
    if (n == 0) return;
    if (to_fp32) {
        cb_point(CB_X16, o.A + NM_X16, n, T16);
        cb_point(CB_O32, o.A + NM_O32, n, T32);
        cb_wait_front(CB_X16, n);
        cb_reserve_back(CB_O32, n);
        for (uint32_t i0 = 0; i0 < n; i0 += 8) {
            const uint32_t cnt = (i0 + 8 <= n) ? 8 : (n - i0);
            tile_regs_acquire();
            load_init(CB_X16);
            for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_X16, i0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_O32);
            for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_O32, i0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_O32, n);
        cb_pop_front(CB_X16, n);
    } else {
        cb_point(CB_X32, o.A + NM_X32, n, T32);
        cb_point(CB_O16, o.A + NM_O16, n, T16);
        cb_wait_front(CB_X32, n);
        cb_reserve_back(CB_O16, n);
        for (uint32_t i0 = 0; i0 < n; i0 += 8) {
            const uint32_t cnt = (i0 + 8 <= n) ? 8 : (n - i0);
            tile_regs_acquire();
            load_init(CB_X32);
            for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_X32, i0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_O16, i0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_O16, n);
        cb_pop_front(CB_X32, n);
    }
}

LW_NOINL void run_mm(const TOp& o) {
    if (o.np == 0) return;
    const uint32_t r_cnt = o.a0;
    const uint32_t m_t = o.a3;
    const bool largek = (o.flags & MF_LARGEK) != 0;
    const bool wbf16 = (o.flags & MF_WBF16) != 0;
    const bool single = (o.flags & MF_SINGLE) != 0;
    const uint32_t col_w = single ? 1u : 2u;
    const bool do_gelu = (o.flags & MF_GELU) != 0;
    const bool has_bias = (o.flags & MF_HAS_BIAS) != 0;
    const bool has_euler = (o.flags & MF_EULER) != 0;
    const bool has_res = (o.flags & (MF_RES_ADD | MF_RES_GATE | MF_EULER)) != 0;
    const bool res_fp32 = has_euler;
    const uint32_t res_cb = res_fp32 ? CB_S32 : CB_R16;
    const uint32_t res_tb = res_fp32 ? T32 : T16;
    const bool has_gate = (o.flags & MF_RES_GATE) != 0;
    const bool out_fp32 = has_euler || ((o.flags & MF_OUT_FP32) != 0);
    const bool all_bfp8 = (o.flags & MF_OUT_BFP8) != 0;
    const uint32_t bfp8_col = ((o.flags & MF_LAST_BFP8) != 0) ? o.a1 : 0xFFFFu;
    const uint32_t p0 = o.a2;
    const uint32_t piece = (o.kt < PIECE) ? o.kt : PIECE;
    const uint32_t nq = o.kt / piece;
    const uint32_t wcb = wbf16 ? CB_W16 : CB_W8;
    const uint32_t wt_bytes = wbf16 ? T16 : T8;
    const uint32_t w_slots = mm_w_slots(largek, wbf16, single);
    const uint32_t pt = col_w * piece;

    if (!largek) {
        const bool in0_bfp8 = (o.flags & MF_IN0_BFP8) != 0;
        const uint32_t icb = in0_bfp8 ? CB_IN08 : CB_IN0;
        const uint32_t itb = in0_bfp8 ? T8 : T16;
        const MmaLay L = make_mma_lay(m_t, has_res, in0_bfp8);
        const uint32_t in_blk = r_cnt * piece;
        cb_point(icb, o.A + L.in0, r_cnt * o.kt, itb);
        cb_point(wcb, o.A + L.w, w_slots * pt, wt_bytes);

        if (single) {
            const uint32_t batch = (r_cnt <= 2u) ? 3u : ((r_cnt == 3u) ? 2u : 1u);
            const uint32_t s16_per = (has_bias ? 1u : 0u) + (has_gate ? 1u : 0u);
            const uint32_t s16_tot = s16_per * o.np;
            const uint32_t s32_tot = has_res ? (r_cnt * o.np) : 0u;
            const uint32_t out_cap = r_cnt * o.np;
            if (s16_tot > 0) cb_point(CB_S16, o.A + L.s16, s16_tot, T16);
            if (s32_tot > 0) cb_point(res_cb, o.A + L.s32, s32_tot, res_tb);
            const uint32_t ocb = out_fp32 ? CB_O32 : CB_O16;
            if (out_fp32) cb_point(CB_O32, o.A + L.o32, out_cap, T32);
            else cb_point(CB_O16, o.A + L.o16, out_cap, T16);

            for (uint32_t g_lo = 0; g_lo < o.np; g_lo += batch) {
                const uint32_t g_cnt = (g_lo + batch <= o.np) ? batch : (o.np - g_lo);
                const uint32_t n_out = r_cnt * g_cnt;

                tile_regs_acquire();
                reconfig_data_format(wcb, icb);
                MATH((llk_math_matmul_init<FAST_FID, MM_THROTTLE, true>(icb, wcb, 0, 1, r_cnt)));
                UNPACK((llk_unpack_AB_matmul_init(icb, wcb, 0, 1, r_cnt, piece)));
                for (uint32_t j = 0; j < g_cnt; ++j) {
                    const uint32_t dst0 = j * r_cnt;
                    for (uint32_t q = 0; q < nq; ++q) {
                        if (g_lo == 0 && j == 0) cb_wait_front(icb, (q + 1u) * in_blk);
                        cb_wait_front(wcb, piece);
                        const uint32_t in0_base = q * in_blk;
                        UNPACK(({
                            for (uint32_t k = 0; k < piece; ++k) {
                                llk_unpack_AB_matmul(icb, wcb, in0_base + k, k, 1, r_cnt, piece);
                            }
                        }));
                        MATH((llk_math_matmul<FAST_FID, MM_THROTTLE, true>(dst0, 1, r_cnt, piece)));
                        cb_pop_front(wcb, piece);
                    }
                }
                if (g_lo == 0) {
                    if (s16_tot > 0) cb_wait_front(CB_S16, s16_tot);
                    if (s32_tot > 0) cb_wait_front(res_cb, s32_tot);
                }

                uint32_t s16_off = 0;
                if (has_bias) {
                    load_init(CB_S16);
                    add_binary_tile_init();
                    for (uint32_t j = 0; j < g_cnt; ++j) {
                        copy_tile(CB_S16, g_lo + j, 6);
                        for (uint32_t ri = 0; ri < r_cnt; ++ri) add_binary_tile(j * r_cnt + ri, 6, j * r_cnt + ri);
                    }
                    s16_off += o.np;
                }
                if (do_gelu) {
                    fast_gelu_init();
                    for (uint32_t i = 0; i < n_out; ++i) fast_gelu(i);
                }
                if (has_gate) {
                    load_init(CB_S16);
                    mul_binary_tile_init();
                    for (uint32_t j = 0; j < g_cnt; ++j) {
                        copy_tile(CB_S16, s16_off + g_lo + j, 6);
                        for (uint32_t ri = 0; ri < r_cnt; ++ri) mul_binary_tile(j * r_cnt + ri, 6, j * r_cnt + ri);
                    }
                }
                if (has_res) {
                    load_init(res_cb);
                    add_binary_tile_init();
                    const uint32_t rbase = g_lo * r_cnt;
                    for (uint32_t i = 0; i < n_out; ++i) {
                        copy_tile(res_cb, rbase + i, 6);
                        add_binary_tile(i, 6, i);
                    }
                }
                tile_regs_commit();

                cb_reserve_back(ocb, n_out);
                tile_regs_wait();
                pack_reconfig_data_format(ocb);
                for (uint32_t i = 0; i < n_out; ++i) pack_tile<true>(i, ocb, i);
                tile_regs_release();
                cb_push_back(ocb, n_out);
            }
            if (s16_tot > 0) cb_pop_front(CB_S16, s16_tot);
            if (s32_tot > 0) cb_pop_front(res_cb, s32_tot);
            cb_pop_front(icb, r_cnt * o.kt);
        } else {
            // Case A col_w=2
            const uint32_t s16_n = (has_bias ? 2u : 0u) + (has_gate ? 2u : 0u);
            const uint32_t s16_cap = (m_t <= 7u) ? (2u * s16_n) : 4u;
            if (s16_n > 0) cb_point(CB_S16, o.A + L.s16, s16_cap, T16);
            if (has_res) cb_point(res_cb, o.A + L.s32, r_cnt * 2u, res_tb);
            if (out_fp32) {
                cb_point(CB_O32, o.A + L.o32, (m_t <= 7u) ? 8u : 4u, T32);
            } else {
                if (!all_bfp8) cb_point(CB_O16, o.A + L.o16, (m_t <= 7u) ? 8u : 12u, T16);
                if (all_bfp8 || bfp8_col != 0xFFFFu) cb_point(CB_O8, o.A + L.o8, (m_t <= 7u) ? 8u : 12u, T8);
            }

            for (uint32_t p = 0; p < o.np; ++p) {
                const uint32_t c0 = 2u * (p0 + p);
                const uint32_t ocb = out_fp32 ? CB_O32 : ((all_bfp8 || c0 >= bfp8_col) ? CB_O8 : CB_O16);
                if (r_cnt == 4u) {
                    // m_t == 13, r_slot == 0 (nq == 6 == W_SLOTS): stream q-major IN0 on p=0, rh=0!
                    cb_wait_front(wcb, nq * pt);
                    if (s16_n > 0) cb_wait_front(CB_S16, s16_n);
                    for (uint32_t rh = 0; rh < 2u; ++rh) {
                        const uint32_t rh_off = rh * 2u * piece;
                        tile_regs_acquire();
                        reconfig_data_format(wcb, icb);
                        MATH((llk_math_matmul_init<FAST_FID, MM_THROTTLE, true>(icb, wcb, 0, 2, 2)));
                        UNPACK((llk_unpack_AB_matmul_init(icb, wcb, 0, 2, 2, piece)));
                        for (uint32_t q = 0; q < nq; ++q) {
                            if (p == 0 && rh == 0) cb_wait_front(icb, (q + 1u) * in_blk);
                            const uint32_t in0_base = q * in_blk + rh_off;
                            const uint32_t w_base = q * pt;
                            UNPACK(({
                                for (uint32_t k = 0; k < piece; ++k) {
                                    llk_unpack_AB_matmul(icb, wcb, in0_base + k, w_base + 2u * k, 2, 2, piece);
                                }
                            }));
                            MATH((llk_math_matmul<FAST_FID, MM_THROTTLE, true>(0, 2, 2, piece)));
                        }
                        if (has_bias) {
                            load_init(CB_S16);
                            copy_tile(CB_S16, 0, 4);
                            copy_tile(CB_S16, 1, 5);
                            add_binary_tile_init();
                            add_binary_tile(0, 4, 0); add_binary_tile(1, 5, 1);
                            add_binary_tile(2, 4, 2); add_binary_tile(3, 5, 3);
                        }
                        if (do_gelu) {
                            fast_gelu_init();
                            fast_gelu(0); fast_gelu(1); fast_gelu(2); fast_gelu(3);
                        }
                        tile_regs_commit();
                        cb_reserve_back(ocb, 4);
                        tile_regs_wait();
                        pack_reconfig_data_format(ocb);
                        for (uint32_t i = 0; i < 4u; ++i) pack_tile<true>(i, ocb, i);
                        tile_regs_release();
                        cb_push_back(ocb, 4);
                    }
                    if (s16_n > 0) cb_pop_front(CB_S16, s16_n);
                    cb_pop_front(wcb, nq * pt);
                } else {
                    // r_cnt in {1, 2, 3} -> DST[0..2*r_cnt-1] (<= 6), DST[6..7] bias/gate/res scratch!
                    tile_regs_acquire();
                    reconfig_data_format(wcb, icb);
                    if (wbf16) {
                        MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE, true>(icb, wcb, 0, 2, r_cnt)));
                    } else {
                        MATH((llk_math_matmul_init<FAST_FID, MM_THROTTLE, true>(icb, wcb, 0, 2, r_cnt)));
                    }
                    UNPACK((llk_unpack_AB_matmul_init(icb, wcb, 0, 2, r_cnt, piece)));
                    for (uint32_t q = 0; q < nq; ++q) {
                        if (p == 0) cb_wait_front(icb, (q + 1u) * in_blk);
                        cb_wait_front(wcb, pt);
                        const uint32_t in0_base = q * in_blk;
                        UNPACK(({
                            for (uint32_t k = 0; k < piece; ++k) {
                                llk_unpack_AB_matmul(icb, wcb, in0_base + k, 2u * k, 2, r_cnt, piece);
                            }
                        }));
                        if (wbf16) {
                            MATH((llk_math_matmul<MM_FID, MM_THROTTLE, true>(0, 2, r_cnt, piece)));
                        } else {
                            MATH((llk_math_matmul<FAST_FID, MM_THROTTLE, true>(0, 2, r_cnt, piece)));
                        }
                        cb_pop_front(wcb, pt);
                    }
                    if (s16_n > 0) cb_wait_front(CB_S16, s16_n);
                    if (has_res) cb_wait_front(res_cb, r_cnt * 2u);
                    uint32_t s16_idx = 0;
                    if (has_bias) {
                        load_init(CB_S16);
                        copy_tile(CB_S16, 0, 6);
                        copy_tile(CB_S16, 1, 7);
                        add_binary_tile_init();
                        for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                            add_binary_tile(ri * 2u + 0u, 6, ri * 2u + 0u);
                            add_binary_tile(ri * 2u + 1u, 7, ri * 2u + 1u);
                        }
                        s16_idx += 2u;
                    }
                    if (do_gelu) {
                        fast_gelu_init();
                        for (uint32_t i = 0; i < r_cnt * 2u; ++i) fast_gelu(i);
                    }
                    if (has_gate) {
                        load_init(CB_S16);
                        copy_tile(CB_S16, s16_idx + 0u, 6);
                        copy_tile(CB_S16, s16_idx + 1u, 7);
                        mul_binary_tile_init();
                        for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                            mul_binary_tile(ri * 2u + 0u, 6, ri * 2u + 0u);
                            mul_binary_tile(ri * 2u + 1u, 7, ri * 2u + 1u);
                        }
                    }
                    if (has_euler) {
                        binop_with_scalar_tile_init();
                        for (uint32_t i = 0; i < r_cnt * 2u; ++i) mul_unary_tile(i, o.a1);
                    }
                    if (has_res) {
                        load_init(res_cb);
                        add_binary_tile_init();
                        for (uint32_t i = 0; i < r_cnt * 2u; ++i) {
                            copy_tile(res_cb, i, 6);
                            add_binary_tile(i, 6, i);
                        }
                    }
                    tile_regs_commit();
                    if (s16_n > 0) cb_pop_front(CB_S16, s16_n);
                    if (has_res) cb_pop_front(res_cb, r_cnt * 2u);

                    cb_reserve_back(ocb, r_cnt * 2u);
                    tile_regs_wait();
                    pack_reconfig_data_format(ocb);
                    for (uint32_t i = 0; i < r_cnt * 2u; ++i) pack_tile<true>(i, ocb, i);
                    tile_regs_release();
                    cb_push_back(ocb, r_cnt * 2u);
                }
            }
            cb_pop_front(icb, r_cnt * o.kt);
        }
    } else {
        // Case B: FFN.2 (K_t=448, bfp8 IN0, bf16 B_XV residual + bf16 B_XV output!)
        const uint32_t in_slots = mm_in0_slots(m_t);
        const uint32_t n_pass = mm_ffn2_passes(m_t);
        const uint32_t in_blk = r_cnt * piece;
        cb_point(CB_IN08, o.A + MMB_IN0, in_slots * in_blk, T8);
        cb_point(wcb, o.A + MMB_W, w_slots * pt, wt_bytes);
        cb_point(CB_S16, o.A + MMB_S16, 2u * o.np, T16);
        cb_point(CB_R16, o.A + MMB_S32, r_cnt * o.np, T16);
        cb_point(CB_PART, o.A + MMB_PART, 8, T32);
        cb_point(CB_O16, o.A + MMB_O32, 20, T16);

        for (uint32_t grp = 0; grp < n_pass; ++grp) {
            uint32_t g_lo = 0;
            const uint32_t g_cnt = mm_ffn2_gcnt(m_t, o.np, grp, g_lo);
            if (g_cnt == 0) continue;
            const uint32_t n_out = r_cnt * g_cnt;

            tile_regs_acquire();
            reconfig_data_format(wcb, CB_IN08);
            MATH((llk_math_matmul_init<FAST_FID, MM_THROTTLE, true>(CB_IN08, wcb, 0, 1, r_cnt)));
            UNPACK((llk_unpack_AB_matmul_init(CB_IN08, wcb, 0, 1, r_cnt, piece)));
            for (uint32_t q = 0; q < nq; ++q) {
                cb_wait_front(CB_IN08, in_blk);
                for (uint32_t j = 0; j < g_cnt; ++j) {
                    cb_wait_front(wcb, piece);
                    const uint32_t dst0 = j * r_cnt;
                    UNPACK(({
                        for (uint32_t k = 0; k < piece; ++k) {
                            llk_unpack_AB_matmul(CB_IN08, wcb, k, k, 1, r_cnt, piece);
                        }
                    }));
                    MATH((llk_math_matmul<FAST_FID, MM_THROTTLE, true>(dst0, 1, r_cnt, piece)));
                    cb_pop_front(wcb, piece);
                }
                cb_pop_front(CB_IN08, in_blk);
            }

            if (grp == 0) {
                cb_wait_front(CB_S16, 2u * o.np);
                cb_wait_front(CB_R16, r_cnt * o.np);
            }

            if (n_out <= 6u) {
                for (uint32_t j = 0; j < g_cnt; ++j) {
                    const uint32_t col_i = g_lo + j;
                    load_init(CB_S16);
                    copy_tile(CB_S16, col_i, 6);
                    copy_tile(CB_S16, o.np + col_i, 7);
                    add_binary_tile_init();
                    for (uint32_t ri = 0; ri < r_cnt; ++ri) add_binary_tile(j * r_cnt + ri, 6, j * r_cnt + ri);
                    mul_binary_tile_init();
                    for (uint32_t ri = 0; ri < r_cnt; ++ri) mul_binary_tile(j * r_cnt + ri, 7, j * r_cnt + ri);
                    load_init(CB_R16);
                    add_binary_tile_init();
                    for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                        copy_tile(CB_R16, col_i * r_cnt + ri, 6);
                        add_binary_tile(j * r_cnt + ri, 6, j * r_cnt + ri);
                    }
                }
                tile_regs_commit();
                cb_reserve_back(CB_O16, n_out);
                tile_regs_wait();
                pack_reconfig_data_format(CB_O16);
                for (uint32_t i = 0; i < n_out; ++i) pack_tile<true>(i, CB_O16, i);
                tile_regs_release();
                cb_push_back(CB_O16, n_out);
            } else {
                // Only r_cnt == 4, g_cnt == 2 (n_out == 8): pack ONCE at end of K -> 2 quick 4-tile epilogues!
                tile_regs_commit();
                cb_reserve_back(CB_PART, 8);
                tile_regs_wait();
                pack_reconfig_data_format(CB_PART);
                for (uint32_t i = 0; i < 8u; ++i) pack_tile<true>(i, CB_PART, i);
                tile_regs_release();
                cb_push_back(CB_PART, 8);

                cb_wait_front(CB_PART, 8);
                cb_reserve_back(CB_O16, 8);
                for (uint32_t j = 0; j < 2u; ++j) {
                    const uint32_t col_i = g_lo + j;
                    tile_regs_acquire();
                    load_init(CB_PART);
                    for (uint32_t ri = 0; ri < 4u; ++ri) copy_tile(CB_PART, j * 4u + ri, ri);
                    load_init(CB_S16);
                    copy_tile(CB_S16, col_i, 6);
                    copy_tile(CB_S16, o.np + col_i, 7);
                    add_binary_tile_init();
                    for (uint32_t ri = 0; ri < 4u; ++ri) add_binary_tile(ri, 6, ri);
                    mul_binary_tile_init();
                    for (uint32_t ri = 0; ri < 4u; ++ri) mul_binary_tile(ri, 7, ri);
                    load_init(CB_R16);
                    for (uint32_t ri = 0; ri < 4u; ++ri) copy_tile(CB_R16, col_i * 4u + ri, 4u + ri);
                    add_binary_tile_init();
                    for (uint32_t ri = 0; ri < 4u; ++ri) add_binary_tile(ri, 4u + ri, ri);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_O16);
                    for (uint32_t ri = 0; ri < 4u; ++ri) pack_tile<true>(ri, CB_O16, j * 4u + ri);
                    tile_regs_release();
                }
                cb_push_back(CB_O16, 8);
                cb_pop_front(CB_PART, 8);
            }
        }
        cb_pop_front(CB_S16, 2u * o.np);
        cb_pop_front(CB_R16, r_cnt * o.np);
    }
}

LW_NOINL void run_norm(const TOp& o) {
    const bool is_rms = (o.flags & NF_RMS) != 0;
    const bool is_rope = (o.flags & NF_ROPE) != 0;
    const bool in_fp32 = (o.flags & NF_IN_FP32) != 0;
    const bool is_aff = (o.flags & NF_AFFINE) != 0;
    const bool out_bfp8 = (o.flags & NF_OUT_BFP8) != 0;
    const uint32_t tg = o.np;
    const bool is_leader = (o.a0 != 0);
    const uint32_t n_stat = is_rms ? 1u : 2u;
    const uint32_t s16_cnt = tg + (is_aff ? tg : 0u) + (is_rope ? 4u : 0u);

    const uint32_t xcb = in_fp32 ? CB_X32 : CB_X16;
    if (in_fp32) cb_point(CB_X32, o.A + NM_X32, tg, T32);
    else cb_point(CB_X16, o.A + NM_X16, tg, T16);
    cb_point(CB_S16, o.A + NM_S16, s16_cnt, T16);
    cb_point(CB_PF, o.A + NM_PF, n_stat, T32);
    cb_point(CB_O32, o.A + NM_O32, n_stat, T32);
    cb_point(CB_MR, o.A + NM_MR, n_stat, T32);
    const uint32_t ocb = out_bfp8 ? CB_O8 : CB_O16;
    const uint32_t otb = out_bfp8 ? T8 : T16;
    cb_point(ocb, o.A + NM_O16, tg, otb);

    cb_wait_front(xcb, tg);

    cb_reserve_back(CB_PF, n_stat);
    tile_regs_acquire();
    if (is_rms && !in_fp32) {
        mul_acc_init(CB_X16, CB_X16);
        for (uint32_t i = 0; i < tg; ++i) mul_acc(CB_X16, CB_X16, i, i, 0);
    } else if (is_rms) {
        load_init(xcb);
        copy_tile(xcb, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 1, 0);
        for (uint32_t i0 = 1u; i0 < tg; i0 += 3u) {
            const uint32_t cnt = (i0 + 3u <= tg) ? 3u : (tg - i0);
            load_init(xcb);
            for (uint32_t j = 0; j < cnt; ++j) copy_tile(xcb, i0 + j, 1u + j);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(1u + j, 1u + j, 4u + j);
            add_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) add_binary_tile(0, 4u + j, 0);
        }
    } else {
        // Batched 3-tile FP32 sum(x) & sum(x^2) — cuts 33 re-inits down to 4!
        load_init(xcb);
        copy_tile(xcb, 0, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);
        for (uint32_t i0 = 1u; i0 < tg; i0 += 3u) {
            const uint32_t cnt = (i0 + 3u <= tg) ? 3u : (tg - i0);
            load_init(xcb);
            for (uint32_t j = 0; j < cnt; ++j) copy_tile(xcb, i0 + j, 2u + j);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(2u + j, 2u + j, 5u + j);
            add_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) {
                add_binary_tile(0, 2u + j, 0);
                add_binary_tile(1, 5u + j, 1);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_PF);
    for (uint32_t s = 0; s < n_stat; ++s) pack_tile<true>(s, CB_PF, s);
    tile_regs_release();
    cb_push_back(CB_PF, n_stat);

    cb_wait_front(CB_PF, n_stat);
    cb_reserve_back(CB_O32, n_stat);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
    for (uint32_t s = 0; s < n_stat; ++s) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, s, CST_ONES, s);
    transpose_dest_init<true, true>();
    for (uint32_t s = 0; s < n_stat; ++s) transpose_dest<true, true>(s);
    tile_regs_commit();
    cb_pop_front(CB_PF, n_stat);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O32);
    for (uint32_t s = 0; s < n_stat; ++s) pack_tile<true>(s, CB_O32, s);
    tile_regs_release();
    cb_push_back(CB_O32, n_stat);

    if (is_leader) {
        cb_point(CB_STAT, o.A + NM_STAT, n_stat, T32);
        cb_wait_front(CB_STAT, n_stat);
        cb_reserve_back(CB_O32, n_stat);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT);
        for (uint32_t s = 0; s < n_stat; ++s) mm_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT, CST_ONES, s, s);
        if (is_rms) {
            fscale(0, INV_D);
            faddc(0, NORM_EPS);
            frsqrt(0);
            transpose_dest_init<true, true>();
            transpose_dest<true, true>(0);
        } else {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_D);
            mul_unary_tile(1, INV_D);
            fmul(0, 0, 2);
            fsub(1, 2, 1);
            faddc(1, NORM_EPS);
            frsqrt(1);
            transpose_dest_init<true, true>();
            transpose_dest<true, true>(0);
            transpose_dest<true, true>(1);
        }
        tile_regs_commit();
        cb_pop_front(CB_STAT, n_stat);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t s = 0; s < n_stat; ++s) pack_tile<true>(s, CB_O32, s);
        tile_regs_release();
        cb_push_back(CB_O32, n_stat);
    }

    cb_wait_front(CB_MR, n_stat);
    cb_wait_front(CB_S16, s16_cnt);
    cb_reserve_back(ocb, tg);
    if (is_rope) {
        const uint32_t n_hloc = tg >> 2;
        for (uint32_t hl = 0; hl < n_hloc; ++hl) {
            const uint32_t hb = hl * 4u;
            for (uint32_t j = 0; j < 2u; ++j) {
                tile_regs_acquire();
                load_init(xcb);
                copy_tile(xcb, hb + j, 0);
                copy_tile(xcb, hb + j + 2u, 1);
                load(CB_MR, 0, 2);
                load_init(CB_S16);
                copy_tile(CB_S16, hb + j, 3);
                copy_tile(CB_S16, hb + j + 2u, 4);
                copy_tile(CB_S16, tg + j, 5);
                copy_tile(CB_S16, tg + 2u + j, 6);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0); mul_binary_tile(0, 3, 0);
                mul_binary_tile(1, 2, 1); mul_binary_tile(1, 4, 1);
                mul_binary_tile(0, 5, 2); mul_binary_tile(1, 6, 3);
                mul_binary_tile(0, 6, 4); mul_binary_tile(1, 5, 7);
                fsub(2, 3, 2);
                fadd(4, 7, 4);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(ocb);
                pack_tile<true>(2, ocb, hb + j);
                pack_tile<true>(4, ocb, hb + j + 2u);
                tile_regs_release();
            }
        }
    } else if (is_rms) {
        for (uint32_t i0 = 0; i0 < tg; i0 += 4u) {
            const uint32_t cnt = (i0 + 4u <= tg) ? 4u : (tg - i0);
            tile_regs_acquire();
            load_init(xcb);
            for (uint32_t j = 0; j < cnt; ++j) copy_tile(xcb, i0 + j, j);
            load(CB_MR, 0, 4);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 4, j);
            load_init(CB_S16);
            for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_S16, i0 + j, 4u + j);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 4u + j, j);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(ocb);
            for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, ocb, i0 + j);
            tile_regs_release();
        }
    } else {
        for (uint32_t i0 = 0; i0 < tg; i0 += 4u) {
            const uint32_t cnt = (i0 + 4u <= tg) ? 4u : (tg - i0);
            tile_regs_acquire();
            load_init(xcb);
            for (uint32_t j = 0; j < cnt; ++j) copy_tile(xcb, i0 + j, j);
            load_init(CB_MR);
            copy_tile(CB_MR, 0, 4);
            copy_tile(CB_MR, 1, 5);
            sub_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) sub_binary_tile(j, 4, j);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 5, j);
            load_init(CB_S16);
            for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_S16, i0 + j, 4u + j);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 4u + j, j);
            load_init(CB_S16);
            for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_S16, tg + i0 + j, 4u + j);
            add_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) add_binary_tile(j, 4u + j, j);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(ocb);
            for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, ocb, i0 + j);
            tile_regs_release();
        }
    }
    cb_push_back(ocb, tg);
    cb_pop_front(CB_MR, n_stat);
    cb_pop_front(CB_S16, s16_cnt);
    cb_pop_front(xcb, tg);
}

LW_NOINL void run_attn(const TOp& o) {
    const uint32_t r_cnt = o.a0;
    const uint32_t kv_mt = o.a1;
    const uint32_t n_heads = o.a2;
    if (n_heads == 0) return;

    const uint32_t ns = (n_heads > 1u) ? 2u : 1u;
    cb_point(CB_Q, o.A + AT_Q, ns * r_cnt * 4u, T16);
    cb_point(CB_K, o.A + AT_K, ns * kv_mt * 4u, T8);
    cb_point(CB_V, o.A + AT_V, ns * kv_mt * 4u, T8);
    cb_point(CB_MSK, o.A + AT_MSK, ns * r_cnt * kv_mt, T16);
    cb_point(CB_SC, o.A + AT_SC, kv_mt, T16);
    cb_point(CB_M, o.A + AT_M, 1, T16);
    cb_point(CB_MF, o.A + AT_MF, 1, T32);
    cb_point(CB_PF, o.A + AT_PF, kv_mt, T32);
    cb_point(CB_O8, o.A + AT_O8, ns * r_cnt * 4u, T8);

    for (uint32_t bi = 0; bi < n_heads; ++bi) {
        cb_wait_front(CB_Q, r_cnt * 4u);
        cb_wait_front(CB_MSK, r_cnt * kv_mt);
        cb_wait_front(CB_K, kv_mt * 4u);
        cb_wait_front(CB_V, kv_mt * 4u);
        cb_reserve_back(CB_O8, r_cnt * 4u);

        for (uint32_t ri = 0; ri < r_cnt; ++ri) {
            const uint32_t qb = ri * 4u;
            const uint32_t mb = ri * kv_mt;

            cb_reserve_back(CB_SC, kv_mt);
            for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 6u) {
                const uint32_t cnt = (kt0 + 6u <= kv_mt) ? 6u : (kv_mt - kt0);
                tile_regs_acquire();
                mm_init_f<ATT_FAST>(CB_Q, CB_K, 1);
                for (uint32_t j = 0; j < cnt; ++j) {
                    const uint32_t kt = kt0 + j;
                    for (uint32_t d = 0; d < 4u; ++d) mm_f<ATT_FAST>(CB_Q, CB_K, qb + d, kt * 4u + d, j);
                }
                load_init(CB_MSK);
                add_binary_tile_init();
                for (uint32_t j = 0; j < cnt; ++j) {
                    copy_tile(CB_MSK, mb + kt0 + j, 7);
                    add_binary_tile(j, 7, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_SC);
                for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_SC, kt0 + j);
                tile_regs_release();
            }
            cb_push_back(CB_SC, kv_mt);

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
            mm_init_f<MathFidelity::HiFi2>(CB_M, CB_CONST, 1);
            mm_f<MathFidelity::HiFi2>(CB_M, CB_CONST, 0, CST_E0, 0);
            tile_regs_commit();
            cb_pop_front(CB_M, 1);
            tile_regs_wait();
            pack_to(0, CB_MF, 0);
            tile_regs_release();
            cb_push_back(CB_MF, 1);

            cb_wait_front(CB_MF, 1);
            cb_reserve_back(CB_PF, kv_mt);
            for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 7u) {
                const uint32_t cnt = (kt0 + 7u <= kv_mt) ? 7u : (kv_mt - kt0);
                tile_regs_acquire();
                load(CB_MF, 0, 7);
                load_init(CB_SC);
                for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_SC, kt0 + j, j);
                sub_binary_tile_init();
                for (uint32_t j = 0; j < cnt; ++j) sub_binary_tile(j, 7, j);
                exp_tile_init<true>();
                for (uint32_t j = 0; j < cnt; ++j) exp_tile<true>(j);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_PF);
                for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_PF, kt0 + j);
                tile_regs_release();
            }
            cb_push_back(CB_PF, kv_mt);
            cb_pop_front(CB_MF, 1);
            cb_pop_front(CB_SC, kv_mt);

            cb_wait_front(CB_PF, kv_mt);
            cb_reserve_back(CB_MF, 1);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
            for (uint32_t kt = 0; kt < kv_mt; ++kt) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, CST_ONES, 0);
            frecip(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_MF, 0);
            tile_regs_release();
            cb_push_back(CB_MF, 1);

            cb_wait_front(CB_MF, 1);
            cb_reserve_back(CB_SC, kv_mt);
            for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 7u) {
                const uint32_t cnt = (kt0 + 7u <= kv_mt) ? 7u : (kv_mt - kt0);
                tile_regs_acquire();
                load(CB_MF, 0, 7);
                load_init(CB_PF);
                for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_PF, kt0 + j, j);
                mul_binary_tile_init();
                for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 7, j);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_SC);
                for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_SC, kt0 + j);
                tile_regs_release();
            }
            cb_push_back(CB_SC, kv_mt);
            cb_pop_front(CB_MF, 1);
            cb_pop_front(CB_PF, kv_mt);

            cb_wait_front(CB_SC, kv_mt);
            tile_regs_acquire();
            reconfig_data_format(CB_V, CB_SC);
            MATH((llk_math_matmul_init<ATT_FAST, MM_THROTTLE, true>(CB_SC, CB_V, 0, 4, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_SC, CB_V, 0, 4, 1, kv_mt)));
            UNPACK(({
                for (uint32_t kt = 0; kt < kv_mt; ++kt) {
                    llk_unpack_AB_matmul(CB_SC, CB_V, kt, kt * 4u, 4, 1, kv_mt);
                }
            }));
            MATH((llk_math_matmul<ATT_FAST, MM_THROTTLE, true>(0, 4, 1, kv_mt)));
            tile_regs_commit();
            cb_pop_front(CB_SC, kv_mt);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O8);
            for (uint32_t d = 0; d < 4u; ++d) pack_tile<true>(d, CB_O8, ri * 4u + d);
            tile_regs_release();
        }
        cb_push_back(CB_O8, r_cnt * 4u);
        cb_pop_front(CB_Q, r_cnt * 4u);
        cb_pop_front(CB_MSK, r_cnt * kv_mt);
        cb_pop_front(CB_K, kv_mt * 4u);
        cb_pop_front(CB_V, kv_mt * 4u);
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
            case OP_MM:         run_mm(o); break;
            case OP_NORM:       run_norm(o); break;
            case OP_ATTN:       run_attn(o); break;
            default: break;
        }
    }
}
