// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL_TP & LW_VIDEO_IMAGINE_TP) TRISC — Multi-Chip TP (TP=2 & TP=4):
//   - 1-Pass L1-Resident FFN.2 on m_t <= 7 (Imagine) + Batched 2-Col Pipelined tp_ar_epilogue
//   - Fused Parallel norm_k || norm_q (OP_NORM_HUB processes 1 or 2 stat tiles in 1 sync!)
//   - Compact < 115 KiB 5-RISC ELF with ALWI mm_f for fast SDPA & Norm!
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
#include "lv_vid_tp_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void lw_gelu_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0], t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0); t1 = sfpi::setsgn(t1, 0);
        v_if(t0 > 4.25f) { t0 = 4.25f; } v_endif;
        v_if(t1 > 4.25f) { t1 = 4.25f; } v_endif;
        sfpi::vFloat q0 = t0 * -1.432145018e-05f + 3.306026920e-04f;
        sfpi::vFloat q1 = t1 * -1.432145018e-05f + 3.306026920e-04f;
        q0 = q0 * t0 + -3.156597493e-03f; q1 = q1 * t1 + -3.156597493e-03f;
        q0 = q0 * t0 + 1.561119035e-02f;  q1 = q1 * t1 + 1.561119035e-02f;
        q0 = q0 * t0 + -3.921917826e-02f; q1 = q1 * t1 + -3.921917826e-02f;
        q0 = q0 * t0 + 3.103299625e-02f;  q1 = q1 * t1 + 3.103299625e-02f;
        q0 = q0 * t0 + 4.830191657e-02f;  q1 = q1 * t1 + 4.830191657e-02f;
        q0 = q0 * t0 + 5.249063484e-03f;  q1 = q1 * t1 + 5.249063484e-03f;
        q0 = q0 * t0 + -3.992681503e-01f; q1 = q1 * t1 + -3.992681503e-01f;
        q0 = q0 * t0 + 4.999349117e-01f;  q1 = q1 * t1 + 4.999349117e-01f;
        q0 = t0 * q0; q1 = t1 * q1;
        sfpi::vFloat x0 = sfpi::dst_reg[0]; sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1]; sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - q1;
        sfpi::dst_reg += 2;
    }
}
inline void lw_gelu_fast_init() {}
}  // namespace ckernel::sfpu
#endif

using namespace lw;
using namespace lvv_tp;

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

LW_OS void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::lw_gelu_fast_init)); }
LW_OS void fast_gelu(uint32_t idst) {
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

ALWI void load_init(uint32_t cb) { reconfig_data_format_srca(cb); copy_init(cb); }
ALWI void load(uint32_t cb, uint32_t tile, uint32_t dst) { load_init(cb); copy_tile(cb, tile, dst); }
ALWI void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
ALWI void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
ALWI void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
LW_OS void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
LW_OS void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
LW_OS void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile(a); }
LW_OS void frecip(uint32_t a) { recip_tile_init(); recip_tile(a); }
LW_OS void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp { uint32_t kind, flags, kt, np, a0, a1, a2, a3, A, slot; };

LW_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_N; ++i) f[i] = read_tile_value(CB_OPD, 0, i);
    cb_pop_front(CB_OPD, 1);
}

LW_OS void run_cast(const TOp& o, bool to_fp32) {
    const uint32_t n = o.np;
    if (n == 0) return;
    const uint32_t icb = to_fp32 ? CB_X16 : CB_X32;
    const uint32_t ocb = to_fp32 ? CB_O32 : CB_O16;
    cb_point(icb, o.A + (to_fp32 ? NM_X16 : NM_X32), n, to_fp32 ? T16 : T32);
    cb_point(ocb, o.A + (to_fp32 ? NM_O32 : NM_O16), n, to_fp32 ? T32 : T16);
    cb_wait_front(icb, n);
    cb_reserve_back(ocb, n);
    for (uint32_t i0 = 0; i0 < n; i0 += 8) {
        const uint32_t cnt = (i0 + 8 <= n) ? 8 : (n - i0);
        tile_regs_acquire();
        load_init(icb); for (uint32_t j = 0; j < cnt; ++j) copy_tile(icb, i0 + j, j);
        tile_regs_commit(); tile_regs_wait();
        pack_reconfig_data_format(ocb); for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, ocb, i0 + j);
        tile_regs_release();
    }
    cb_push_back(ocb, n);
    cb_pop_front(icb, n);
}

// Batched 2-column pipelined bfp8 post-AllReduce epilogue (overlaps DRAM write with next batch!)
LW_OS void tp_ar_epilogue(
    uint32_t r_cnt, uint32_t np, bool has_bias, bool has_gate, bool has_res,
    uint32_t ar_slot, uint32_t o16_addr, uint32_t A) {
    const uint32_t n_out = r_cnt * np;
    const uint32_t s16_tot = ((has_bias ? 1u : 0u) + (has_gate ? 1u : 0u)) * np;
    constexpr uint32_t PEER_TILES = (TP_SIZE - 1u) * AR_CORE_TILES;
    const uint32_t e_batch = (r_cnt <= 2u) ? 2u : 1u;

    cb_point(CB_IN08, A + AR_LOCAL_OFF, n_out, T8);
    cb_point(CB_PEER, A + AR_PEER_BASE + ar_slot * (TP_SIZE - 1u) * AR_CORE_BYTES, PEER_TILES, T8);
    cb_point(CB_O16, o16_addr, n_out, T16);

    if (s16_tot > 0) cb_wait_front(CB_S16, s16_tot);
    if (has_res) cb_wait_front(CB_R16, n_out);
    cb_wait_front(CB_IN08, n_out);
    cb_wait_front(CB_PEER, PEER_TILES);

    for (uint32_t j0 = 0; j0 < np; j0 += e_batch) {
        const uint32_t jc = (j0 + e_batch <= np) ? e_batch : (np - j0);
        const uint32_t nb = jc * r_cnt;  // <= 4 tiles -> fits in DST[0..3], DST[4..7] scratch!
        const uint32_t t0 = j0 * r_cnt;

        tile_regs_acquire();
        load_init(CB_IN08);
        for (uint32_t i = 0; i < nb; ++i) copy_tile(CB_IN08, t0 + i, i);
        for (uint32_t p = 0; p < TP_SIZE - 1u; ++p) {
            load_init(CB_PEER);
            for (uint32_t i = 0; i < nb; ++i) copy_tile(CB_PEER, p * AR_CORE_TILES + t0 + i, 4u + i);
            add_binary_tile_init();
            for (uint32_t i = 0; i < nb; ++i) add_binary_tile(i, 4u + i, i);
        }
        uint32_t s16_off = 0;
        if (has_bias) {
            load_init(CB_S16);
            for (uint32_t dj = 0; dj < jc; ++dj) copy_tile(CB_S16, j0 + dj, 4u + dj);
            add_binary_tile_init();
            for (uint32_t dj = 0; dj < jc; ++dj)
                for (uint32_t ri = 0; ri < r_cnt; ++ri) add_binary_tile(dj * r_cnt + ri, 4u + dj, dj * r_cnt + ri);
            s16_off += np;
        }
        if (has_gate) {
            load_init(CB_S16);
            for (uint32_t dj = 0; dj < jc; ++dj) copy_tile(CB_S16, s16_off + j0 + dj, 4u + dj);
            mul_binary_tile_init();
            for (uint32_t dj = 0; dj < jc; ++dj)
                for (uint32_t ri = 0; ri < r_cnt; ++ri) mul_binary_tile(dj * r_cnt + ri, 4u + dj, dj * r_cnt + ri);
        }
        if (has_res) {
            load_init(CB_R16);
            for (uint32_t i = 0; i < nb; ++i) copy_tile(CB_R16, t0 + i, 4u + i);
            add_binary_tile_init();
            for (uint32_t i = 0; i < nb; ++i) add_binary_tile(i, 4u + i, i);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O16, nb);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t i = 0; i < nb; ++i) pack_tile<true>(i, CB_O16, i);
        tile_regs_release();
        cb_push_back(CB_O16, nb);
    }

    cb_pop_front(CB_IN08, n_out);
    cb_pop_front(CB_PEER, PEER_TILES);
    if (s16_tot > 0) cb_pop_front(CB_S16, s16_tot);
    if (has_res) cb_pop_front(CB_R16, n_out);
}

LW_NOINL void run_mm(const TOp& o) {
    if (o.np == 0) return;
    const uint32_t r_cnt = o.a0, m_t = o.a3;
    const bool largek = (o.flags & MF_LARGEK) != 0;
    const bool wbf16 = (o.flags & MF_WBF16) != 0;
    const bool single = (o.flags & MF_SINGLE) != 0;
    const bool do_ar = (o.flags & MF_TP_AR) != 0;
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
    const uint32_t piece = mm_piece_of(o.kt);
    const uint32_t nq = o.kt / piece;
    const uint32_t wcb = wbf16 ? CB_W16 : CB_W8;
    const uint32_t wt_bytes = wbf16 ? T16 : T8;
    const uint32_t w_slots = mm_w_slots(largek, wbf16, single);
    const uint32_t pt = col_w * piece;

    if (!largek) {
        const bool in0_bfp8 = (o.flags & MF_IN0_BFP8) != 0;
        const uint32_t icb = in0_bfp8 ? CB_IN08 : CB_IN0;
        const uint32_t itb = in0_bfp8 ? T8 : T16;
        const MmaLay L = make_mma_lay(m_t, in0_bfp8);
        const uint32_t in_blk = r_cnt * piece;
        cb_point(icb, o.A + L.in0, r_cnt * o.kt, itb);
        cb_point(wcb, o.A + L.w, w_slots * pt, wt_bytes);

        if (single) {
            const uint32_t batch = do_ar ? ((r_cnt <= 2u) ? 4u : 2u)
                                         : ((r_cnt <= 2u) ? 3u : ((r_cnt == 3u) ? 2u : 1u));
            const uint32_t s16_tot = ((has_bias ? 1u : 0u) + (has_gate ? 1u : 0u)) * o.np;
            const uint32_t s32_tot = has_res ? (r_cnt * o.np) : 0u;
            const uint32_t out_cap = r_cnt * o.np;
            if (s16_tot > 0) cb_point(CB_S16, o.A + L.s16, s16_tot, T16);
            if (s32_tot > 0) cb_point(res_cb, o.A + L.s32, s32_tot, res_tb);
            const uint32_t ocb = do_ar ? CB_ARLOC : CB_O16;
            cb_point(ocb, o.A + (do_ar ? AR_LOCAL_OFF : L.o16), out_cap, do_ar ? T8 : T16);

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
                            for (uint32_t k = 0; k < piece; ++k)
                                llk_unpack_AB_matmul(icb, wcb, in0_base + k, k, 1, r_cnt, piece);
                        }));
                        MATH((llk_math_matmul<FAST_FID, MM_THROTTLE, true>(dst0, 1, r_cnt, piece)));
                        cb_pop_front(wcb, piece);
                    }
                }
                if (!do_ar && has_bias) {
                    if (g_lo == 0) cb_wait_front(CB_S16, s16_tot);
                    load_init(CB_S16); add_binary_tile_init();
                    for (uint32_t j = 0; j < g_cnt; ++j) {
                        copy_tile(CB_S16, g_lo + j, 6);
                        for (uint32_t ri = 0; ri < r_cnt; ++ri) add_binary_tile(j * r_cnt + ri, 6, j * r_cnt + ri);
                    }
                }
                tile_regs_commit();
                if (g_lo + g_cnt >= o.np) cb_pop_front(icb, r_cnt * o.kt);
                cb_reserve_back(ocb, n_out);
                tile_regs_wait();
                pack_reconfig_data_format(ocb);
                for (uint32_t i = 0; i < n_out; ++i) pack_tile<true>(i, ocb, i);
                tile_regs_release();
                cb_push_back(ocb, n_out);
            }
            if (do_ar) tp_ar_epilogue(r_cnt, o.np, has_bias, has_gate, has_res, o.slot, o.A + L.o16, o.A);
            else if (s16_tot > 0) cb_pop_front(CB_S16, s16_tot);
        } else {
            const uint32_t s16_n = (has_bias ? 2u : 0u) + (has_gate ? 2u : 0u);
            const uint32_t s16_cap = (m_t <= 7u) ? (2u * s16_n) : 4u;
            if (s16_n > 0) cb_point(CB_S16, o.A + L.s16, s16_cap, T16);
            if (has_res) cb_point(res_cb, o.A + L.s32, r_cnt * 2u, res_tb);
            if (out_fp32) cb_point(CB_O32, o.A + L.o32, (m_t <= 7u) ? 8u : 4u, T32);
            else {
                if (!all_bfp8) cb_point(CB_O16, o.A + L.o16, (m_t <= 7u) ? 8u : 12u, T16);
                if (all_bfp8 || bfp8_col != 0xFFFFu) cb_point(CB_O8, o.A + L.o8, (m_t <= 7u) ? 8u : 12u, T8);
            }

            for (uint32_t p = 0; p < o.np; ++p) {
                const uint32_t c0 = 2u * (p0 + p);
                const uint32_t ocb = out_fp32 ? CB_O32 : ((all_bfp8 || c0 >= bfp8_col) ? CB_O8 : CB_O16);
                if (r_cnt == 4u) {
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
                            const uint32_t in0_base = q * in_blk + rh_off, w_base = q * pt;
                            UNPACK(({
                                for (uint32_t k = 0; k < piece; ++k)
                                    llk_unpack_AB_matmul(icb, wcb, in0_base + k, w_base + 2u * k, 2, 2, piece);
                            }));
                            MATH((llk_math_matmul<FAST_FID, MM_THROTTLE, true>(0, 2, 2, piece)));
                        }
                        if (has_bias) {
                            load_init(CB_S16); copy_tile(CB_S16, 0, 4); copy_tile(CB_S16, 1, 5);
                            add_binary_tile_init();
                            add_binary_tile(0, 4, 0); add_binary_tile(1, 5, 1);
                            add_binary_tile(2, 4, 2); add_binary_tile(3, 5, 3);
                        }
                        if (do_gelu) { fast_gelu_init(); for (uint32_t i = 0; i < 4u; ++i) fast_gelu(i); }
                        tile_regs_commit();
                        cb_reserve_back(ocb, 4); tile_regs_wait();
                        pack_reconfig_data_format(ocb); for (uint32_t i = 0; i < 4u; ++i) pack_tile<true>(i, ocb, i);
                        tile_regs_release(); cb_push_back(ocb, 4);
                    }
                    if (s16_n > 0) cb_pop_front(CB_S16, s16_n);
                    cb_pop_front(wcb, nq * pt);
                } else {
                    tile_regs_acquire();
                    reconfig_data_format(wcb, icb);
                    if (wbf16) MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE, true>(icb, wcb, 0, 2, r_cnt)));
                    else       MATH((llk_math_matmul_init<FAST_FID, MM_THROTTLE, true>(icb, wcb, 0, 2, r_cnt)));
                    UNPACK((llk_unpack_AB_matmul_init(icb, wcb, 0, 2, r_cnt, piece)));
                    for (uint32_t q = 0; q < nq; ++q) {
                        if (p == 0) cb_wait_front(icb, (q + 1u) * in_blk);
                        cb_wait_front(wcb, pt);
                        const uint32_t in0_base = q * in_blk;
                        UNPACK(({
                            for (uint32_t k = 0; k < piece; ++k)
                                llk_unpack_AB_matmul(icb, wcb, in0_base + k, 2u * k, 2, r_cnt, piece);
                        }));
                        if (wbf16) MATH((llk_math_matmul<MM_FID, MM_THROTTLE, true>(0, 2, r_cnt, piece)));
                        else       MATH((llk_math_matmul<FAST_FID, MM_THROTTLE, true>(0, 2, r_cnt, piece)));
                        cb_pop_front(wcb, pt);
                    }
                    if (s16_n > 0) cb_wait_front(CB_S16, s16_n);
                    if (has_res) cb_wait_front(res_cb, r_cnt * 2u);
                    if (has_bias) {
                        load_init(CB_S16); copy_tile(CB_S16, 0, 6); copy_tile(CB_S16, 1, 7);
                        add_binary_tile_init();
                        for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                            add_binary_tile(ri * 2u + 0u, 6, ri * 2u + 0u);
                            add_binary_tile(ri * 2u + 1u, 7, ri * 2u + 1u);
                        }
                    }
                    if (do_gelu) { fast_gelu_init(); for (uint32_t i = 0; i < r_cnt * 2u; ++i) fast_gelu(i); }
                    if (has_euler) {
                        binop_with_scalar_tile_init();
                        for (uint32_t i = 0; i < r_cnt * 2u; ++i) mul_unary_tile(i, o.a1);
                    }
                    if (has_res) {
                        load_init(res_cb); add_binary_tile_init();
                        for (uint32_t i = 0; i < r_cnt * 2u; ++i) { copy_tile(res_cb, i, 6); add_binary_tile(i, 6, i); }
                    }
                    tile_regs_commit();
                    if (s16_n > 0) cb_pop_front(CB_S16, s16_n);
                    if (has_res) cb_pop_front(res_cb, r_cnt * 2u);
                    cb_reserve_back(ocb, r_cnt * 2u); tile_regs_wait();
                    pack_reconfig_data_format(ocb); for (uint32_t i = 0; i < r_cnt * 2u; ++i) pack_tile<true>(i, ocb, i);
                    tile_regs_release(); cb_push_back(ocb, r_cnt * 2u);
                }
            }
            cb_pop_front(icb, r_cnt * o.kt);
        }
    } else {
        // Case B: Row-Parallel FFN.2 (1-pass L1-resident IN0 on m_t <= 7; streaming on m_t == 13; bfp8 AR!)
        const bool is_1pass = (m_t <= 7u);
        const uint32_t in_slots = mm_in0_slots(m_t);
        const uint32_t n_pass = mm_ffn2_passes(m_t);
        const uint32_t in_blk = r_cnt * piece;
        cb_point(CB_IN08, o.A + MMB_IN0, is_1pass ? (r_cnt * o.kt) : (in_slots * in_blk), T8);
        cb_point(wcb, o.A + mmb_w_off(m_t), w_slots * pt, wt_bytes);
        cb_point(CB_S16, o.A + mmb_s16_off(m_t), 2u * o.np, T16);
        cb_point(CB_R16, o.A + mmb_r16_off(m_t), r_cnt * o.np, T16);
        cb_point(CB_ARLOC, o.A + AR_LOCAL_OFF, r_cnt * o.np, T8);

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
                if (is_1pass) {
                    if (grp == 0) cb_wait_front(CB_IN08, (q + 1u) * in_blk);
                } else {
                    cb_wait_front(CB_IN08, in_blk);
                }
                const uint32_t in0_base = is_1pass ? (q * in_blk) : 0u;
                for (uint32_t j = 0; j < g_cnt; ++j) {
                    cb_wait_front(wcb, piece);
                    const uint32_t dst0 = j * r_cnt;
                    UNPACK(({
                        for (uint32_t k = 0; k < piece; ++k)
                            llk_unpack_AB_matmul(CB_IN08, wcb, in0_base + k, k, 1, r_cnt, piece);
                    }));
                    MATH((llk_math_matmul<FAST_FID, MM_THROTTLE, true>(dst0, 1, r_cnt, piece)));
                    cb_pop_front(wcb, piece);
                }
                if (!is_1pass) cb_pop_front(CB_IN08, in_blk);
            }
            tile_regs_commit();
            if (is_1pass && g_lo + g_cnt >= o.np) cb_pop_front(CB_IN08, r_cnt * o.kt);
            cb_reserve_back(CB_ARLOC, n_out);
            tile_regs_wait();
            pack_reconfig_data_format(CB_ARLOC);
            for (uint32_t i = 0; i < n_out; ++i) pack_tile<true>(i, CB_ARLOC, i);
            tile_regs_release();
            cb_push_back(CB_ARLOC, n_out);
        }

        tp_ar_epilogue(r_cnt, o.np, true, true, true, o.slot, o.A + mmb_o16_off(m_t), o.A);
    }
}

// HUB TRISC reduction for exact full-width RMSNorm(3072): handles 1 tile (K/CA_Q) OR 2 tiles (fused K||Q)!
LW_OS void run_norm_hub(const TOp& o) {
    const uint32_t n_qk = o.a0;
    const uint32_t peer_k = o.A + HUB_STAT_PEER_K + o.slot * (TP_SIZE - 1u) * T32;
    const uint32_t peer_q = o.A + HUB_STAT_PEER_Q + o.slot * (TP_SIZE - 1u) * T32;
    cb_point(CB_STAT, o.A + HUB_STAT_LOCAL, n_qk, T32);
    cb_point(CB_MR, peer_k, TP_SIZE - 1u, T32);
    if (n_qk == 2u) cb_point(CB_X32, peer_q, TP_SIZE - 1u, T32);
    cb_point(CB_O32, o.A + HUB_STAT_O32, n_qk, T32);

    cb_wait_front(CB_STAT, n_qk);
    cb_wait_front(CB_MR, TP_SIZE - 1u);
    if (n_qk == 2u) cb_wait_front(CB_X32, TP_SIZE - 1u);
    cb_reserve_back(CB_O32, n_qk);

    tile_regs_acquire();
    for (uint32_t qki = 0; qki < n_qk; ++qki) {
        const uint32_t pcb = (qki == 0u) ? CB_MR : CB_X32;
        load(CB_STAT, qki, qki);
        for (uint32_t p = 0; p < TP_SIZE - 1u; ++p) { load(pcb, p, 2u); fadd(qki, 2u, qki); }
        fscale(qki, INV_D); faddc(qki, NORM_EPS); frsqrt(qki);
    }
    tile_regs_commit();
    cb_pop_front(CB_STAT, n_qk);
    cb_pop_front(CB_MR, TP_SIZE - 1u);
    if (n_qk == 2u) cb_pop_front(CB_X32, TP_SIZE - 1u);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O32);
    for (uint32_t qki = 0; qki < n_qk; ++qki) pack_tile<true>(qki, CB_O32, qki);
    tile_regs_release();
    cb_push_back(CB_O32, n_qk);
}

LW_OS void run_norm(const TOp& o) {
    const bool is_rms = (o.flags & NF_RMS) != 0;
    const bool is_tp_rms = (o.flags & NF_TP_RMS) != 0;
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
    cb_point(ocb, o.A + NM_O16, tg, out_bfp8 ? T8 : T16);

    cb_wait_front(xcb, tg);
    cb_reserve_back(CB_PF, n_stat);
    tile_regs_acquire();
    if (is_rms && !in_fp32) {
        mul_acc_init(CB_X16, CB_X16);
        for (uint32_t i = 0; i < tg; ++i) mul_acc(CB_X16, CB_X16, i, i, 0);
    } else if (!is_rms && !in_fp32) {
        // Fast FPU sum_x (DST[0]) & sum_x2 (DST[1]) — ZERO SFPU copies/muls/adds!
        mul_acc_init(CB_X16, CB_CONST);
        for (uint32_t i = 0; i < tg; ++i) mul_acc(CB_X16, CB_CONST, i, CST_ONES, 0);
        mul_acc_init(CB_X16, CB_X16);
        for (uint32_t i = 0; i < tg; ++i) mul_acc(CB_X16, CB_X16, i, i, 1);
    } else if (is_rms) {
        load_init(xcb); copy_tile(xcb, 0, 1);
        mul_binary_tile_init(); mul_binary_tile(1, 1, 0);
        for (uint32_t i0 = 1u; i0 < tg; i0 += 3u) {
            const uint32_t cnt = (i0 + 3u <= tg) ? 3u : (tg - i0);
            load_init(xcb); for (uint32_t j = 0; j < cnt; ++j) copy_tile(xcb, i0 + j, 1u + j);
            mul_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(1u + j, 1u + j, 4u + j);
            add_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) add_binary_tile(0, 4u + j, 0);
        }
    } else {
        load_init(xcb); copy_tile(xcb, 0, 0);
        mul_binary_tile_init(); mul_binary_tile(0, 0, 1);
        for (uint32_t i0 = 1u; i0 < tg; i0 += 3u) {
            const uint32_t cnt = (i0 + 3u <= tg) ? 3u : (tg - i0);
            load_init(xcb); for (uint32_t j = 0; j < cnt; ++j) copy_tile(xcb, i0 + j, 2u + j);
            mul_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(2u + j, 2u + j, 5u + j);
            add_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) { add_binary_tile(0, 2u + j, 0); add_binary_tile(1, 5u + j, 1); }
        }
    }
    tile_regs_commit(); tile_regs_wait();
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
    tile_regs_commit(); cb_pop_front(CB_PF, n_stat); tile_regs_wait();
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
        if (!is_tp_rms) {
            if (is_rms) {
                fscale(0, INV_D); faddc(0, NORM_EPS); frsqrt(0);
                transpose_dest_init<true, true>(); transpose_dest<true, true>(0);
            } else {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, INV_D); mul_unary_tile(1, INV_D);
                fmul(0, 0, 2); fsub(1, 2, 1); faddc(1, NORM_EPS); frsqrt(1);
                transpose_dest_init<true, true>();
                transpose_dest<true, true>(0); transpose_dest<true, true>(1);
            }
        }
        tile_regs_commit(); cb_pop_front(CB_STAT, n_stat); tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t s = 0; s < n_stat; ++s) pack_tile<true>(s, CB_O32, s);
        tile_regs_release();
        cb_push_back(CB_O32, n_stat);

        if (is_tp_rms) {
            cb_point(CB_STAT, o.A + NM_STAT + T32, 1, T32);
            cb_wait_front(CB_STAT, 1);
            cb_reserve_back(CB_O32, 1);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT, CST_ONES, 0, 0);
            transpose_dest_init<true, true>(); transpose_dest<true, true>(0);
            tile_regs_commit(); cb_pop_front(CB_STAT, 1); tile_regs_wait();
            pack_to(0, CB_O32, 0);
            tile_regs_release();
            cb_push_back(CB_O32, 1);
        }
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
                load_init(xcb); copy_tile(xcb, hb + j, 0); copy_tile(xcb, hb + j + 2u, 1);
                load(CB_MR, 0, 2);
                load_init(CB_S16);
                copy_tile(CB_S16, hb + j, 3); copy_tile(CB_S16, hb + j + 2u, 4);
                copy_tile(CB_S16, tg + j, 5); copy_tile(CB_S16, tg + 2u + j, 6);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0); mul_binary_tile(0, 3, 0);
                mul_binary_tile(1, 2, 1); mul_binary_tile(1, 4, 1);
                mul_binary_tile(0, 5, 2); mul_binary_tile(1, 6, 3);
                mul_binary_tile(0, 6, 4); mul_binary_tile(1, 5, 7);
                fsub(2, 3, 2); fadd(4, 7, 4);
                tile_regs_commit(); tile_regs_wait();
                pack_reconfig_data_format(ocb);
                pack_tile<true>(2, ocb, hb + j); pack_tile<true>(4, ocb, hb + j + 2u);
                tile_regs_release();
            }
        }
    } else if (is_rms) {
        for (uint32_t i0 = 0; i0 < tg; i0 += 4u) {
            const uint32_t cnt = (i0 + 4u <= tg) ? 4u : (tg - i0);
            tile_regs_acquire();
            load_init(xcb); for (uint32_t j = 0; j < cnt; ++j) copy_tile(xcb, i0 + j, j);
            load(CB_MR, 0, 4);
            mul_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 4, j);
            load_init(CB_S16); for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_S16, i0 + j, 4u + j);
            mul_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 4u + j, j);
            tile_regs_commit(); tile_regs_wait();
            pack_reconfig_data_format(ocb); for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, ocb, i0 + j);
            tile_regs_release();
        }
    } else {
        for (uint32_t i0 = 0; i0 < tg; i0 += 4u) {
            const uint32_t cnt = (i0 + 4u <= tg) ? 4u : (tg - i0);
            tile_regs_acquire();
            load_init(xcb); for (uint32_t j = 0; j < cnt; ++j) copy_tile(xcb, i0 + j, j);
            load_init(CB_MR); copy_tile(CB_MR, 0, 4); copy_tile(CB_MR, 1, 5);
            sub_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) sub_binary_tile(j, 4, j);
            mul_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 5, j);
            load_init(CB_S16); for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_S16, i0 + j, 4u + j);
            mul_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 4u + j, j);
            load_init(CB_S16); for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_S16, tg + i0 + j, 4u + j);
            add_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) add_binary_tile(j, 4u + j, j);
            tile_regs_commit(); tile_regs_wait();
            pack_reconfig_data_format(ocb); for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, ocb, i0 + j);
            tile_regs_release();
        }
    }
    cb_push_back(ocb, tg);
    cb_pop_front(CB_MR, n_stat);
    cb_pop_front(CB_S16, s16_cnt);
    cb_pop_front(xcb, tg);
}

LW_OS void run_attn(const TOp& o) {
    const uint32_t r_cnt = o.a0, kv_mt = o.a1, n_heads = o.a2;
    if (n_heads == 0) return;

    cb_point(CB_Q, o.A + AT_Q, r_cnt * 4u, T16);
    cb_point(CB_K, o.A + AT_K, kv_mt * 4u, T8);
    cb_point(CB_V, o.A + AT_V, kv_mt * 4u, T8);
    cb_point(CB_MSK, o.A + AT_MSK, r_cnt * kv_mt, T16);
    cb_point(CB_SC, o.A + AT_SC, kv_mt, T16);
    cb_point(CB_M, o.A + AT_M, 1, T16);
    cb_point(CB_MF, o.A + AT_MF, 1, T32);
    cb_point(CB_PF, o.A + AT_PF, kv_mt, T32);
    cb_point(CB_O8, o.A + AT_O8, r_cnt * 4u, T8);

    cb_wait_front(CB_Q, r_cnt * 4u); cb_wait_front(CB_MSK, r_cnt * kv_mt);
    cb_wait_front(CB_K, kv_mt * 4u);
    cb_reserve_back(CB_O8, r_cnt * 4u);

    for (uint32_t ri = 0; ri < r_cnt; ++ri) {
        const uint32_t qb = ri * 4u, mb = ri * kv_mt;

        cb_reserve_back(CB_SC, kv_mt);
        for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 6u) {
            const uint32_t cnt = (kt0 + 6u <= kv_mt) ? 6u : (kv_mt - kt0);
            tile_regs_acquire();
            mm_init_f<ATT_FAST>(CB_Q, CB_K, 1);
            for (uint32_t j = 0; j < cnt; ++j)
                for (uint32_t d = 0; d < 4u; ++d) mm_f<ATT_FAST>(CB_Q, CB_K, qb + d, (kt0 + j) * 4u + d, j);
            load_init(CB_MSK); add_binary_tile_init();
            for (uint32_t j = 0; j < cnt; ++j) { copy_tile(CB_MSK, mb + kt0 + j, 7); add_binary_tile(j, 7, j); }
            tile_regs_commit(); tile_regs_wait();
            pack_reconfig_data_format(CB_SC); for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_SC, kt0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_SC, kv_mt);

        cb_wait_front(CB_SC, kv_mt); cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        reconfig_data_format(CB_SC, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
        for (uint32_t kt = 0; kt < kv_mt; ++kt) reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, kt, CST_ONES, 0);
        reduce_uninit();
        tile_regs_commit(); tile_regs_wait(); pack_to(0, CB_M, 0); tile_regs_release();
        cb_push_back(CB_M, 1);

        cb_wait_front(CB_M, 1); cb_reserve_back(CB_MF, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi2>(CB_M, CB_CONST, 1);
        mm_f<MathFidelity::HiFi2>(CB_M, CB_CONST, 0, CST_E0, 0);
        tile_regs_commit(); cb_pop_front(CB_M, 1); tile_regs_wait(); pack_to(0, CB_MF, 0); tile_regs_release();
        cb_push_back(CB_MF, 1);

        cb_wait_front(CB_MF, 1); cb_reserve_back(CB_PF, kv_mt);
        for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 7u) {
            const uint32_t cnt = (kt0 + 7u <= kv_mt) ? 7u : (kv_mt - kt0);
            tile_regs_acquire();
            load(CB_MF, 0, 7);
            load_init(CB_SC); for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_SC, kt0 + j, j);
            sub_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) sub_binary_tile(j, 7, j);
            exp_tile_init<true>(); for (uint32_t j = 0; j < cnt; ++j) exp_tile<true>(j);
            tile_regs_commit(); tile_regs_wait();
            pack_reconfig_data_format(CB_PF); for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_PF, kt0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_PF, kv_mt); cb_pop_front(CB_MF, 1); cb_pop_front(CB_SC, kv_mt);

        cb_wait_front(CB_PF, kv_mt); cb_reserve_back(CB_MF, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
        for (uint32_t kt = 0; kt < kv_mt; ++kt) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, CST_ONES, 0);
        frecip(0);
        tile_regs_commit(); tile_regs_wait(); pack_to(0, CB_MF, 0); tile_regs_release();
        cb_push_back(CB_MF, 1);

        cb_wait_front(CB_MF, 1); cb_reserve_back(CB_SC, kv_mt);
        for (uint32_t kt0 = 0; kt0 < kv_mt; kt0 += 7u) {
            const uint32_t cnt = (kt0 + 7u <= kv_mt) ? 7u : (kv_mt - kt0);
            tile_regs_acquire();
            load(CB_MF, 0, 7);
            load_init(CB_PF); for (uint32_t j = 0; j < cnt; ++j) copy_tile(CB_PF, kt0 + j, j);
            mul_binary_tile_init(); for (uint32_t j = 0; j < cnt; ++j) mul_binary_tile(j, 7, j);
            tile_regs_commit(); tile_regs_wait();
            pack_reconfig_data_format(CB_SC); for (uint32_t j = 0; j < cnt; ++j) pack_tile<true>(j, CB_SC, kt0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_SC, kv_mt); cb_pop_front(CB_MF, 1); cb_pop_front(CB_PF, kv_mt);

        cb_wait_front(CB_SC, kv_mt);
        if (ri == 0u) cb_wait_front(CB_V, kv_mt * 4u);
        tile_regs_acquire();
        reconfig_data_format(CB_V, CB_SC);
        MATH((llk_math_matmul_init<ATT_FAST, MM_THROTTLE, true>(CB_SC, CB_V, 0, 4, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SC, CB_V, 0, 4, 1, kv_mt)));
        UNPACK(({
            for (uint32_t kt = 0; kt < kv_mt; ++kt) llk_unpack_AB_matmul(CB_SC, CB_V, kt, kt * 4u, 4, 1, kv_mt);
        }));
        MATH((llk_math_matmul<ATT_FAST, MM_THROTTLE, true>(0, 4, 1, kv_mt)));
        tile_regs_commit(); cb_pop_front(CB_SC, kv_mt); tile_regs_wait();
        pack_reconfig_data_format(CB_O8); for (uint32_t d = 0; d < 4u; ++d) pack_tile<true>(d, CB_O8, ri * 4u + d);
        tile_regs_release();
    }
    cb_push_back(CB_O8, r_cnt * 4u);
    cb_pop_front(CB_Q, r_cnt * 4u); cb_pop_front(CB_MSK, r_cnt * kv_mt);
    cb_pop_front(CB_K, kv_mt * 4u); cb_pop_front(CB_V, kv_mt * 4u);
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
            case OP_NORM_HUB:   run_norm_hub(o); break;
            case OP_ATTN:       run_attn(o); break;
            default: break;
        }
    }
}
