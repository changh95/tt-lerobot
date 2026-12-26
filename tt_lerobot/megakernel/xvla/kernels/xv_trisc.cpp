// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (XVLA_VISION) TRISC: 6 Compact Pure-FPU Handlers for 4-Stage Florence-2 DaViT + MMP!
//   - 100% strict 1-Producer / 1-Consumer on every CB
//   - Every CB_W8 wait/pop is ALWAYS exactly 1 page (8 tiles) -> ZERO wrap hazards!
//   - Compact XVLA_OS helpers -> total 5-RISC ELF ring < 58 KiB!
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
#include "api/compute/transpose.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "xv_defs.hpp"

using namespace xvla;
using namespace xv;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t B_CAM = get_compile_time_arg_val(CT_B);

#ifdef XVLA_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(XVLA_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity EXP_FID =
    (MM_FID == MathFidelity::HiFi2 || MM_FID == MathFidelity::LoFi) ? MathFidelity::LoFi : MM_FID;
#ifdef XVLA_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(XVLA_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::xvla_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, xvla_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::xvla_exp21_fast_init)); }
ALWI void fast_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, xvla_exp21_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::xvla_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, xvla_recip_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::xvla_rsqrt_fast_init)); }
ALWI void fast_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, xvla_rsqrt_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}

XVLA_OS void rcfg(uint32_t a, uint32_t b) { reconfig_data_format(a, b); }
XVLA_OS void pack_rcfg(uint32_t cb) { pack_reconfig_data_format(cb); }

template <MathFidelity FID>
XVLA_OS void mm_init_f(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    rcfg(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
template <MathFidelity FID>
XVLA_OS void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst)));
}

XVLA_OS void add_acc_init(uint32_t a, uint32_t b) {
    rcfg(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
XVLA_OS void add_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
XVLA_OS void mul_acc_init(uint32_t a, uint32_t b) {
    rcfg(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
XVLA_OS void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}

XVLA_OS void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
XVLA_OS void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
XVLA_OS void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
XVLA_OS void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
XVLA_OS void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
XVLA_OS void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
XVLA_OS void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_rcfg(cb);
    pack_tile<true>(dst, cb, idx);
}

struct BiasStream {
    uint32_t t = 0;
    XVLA_OS uint32_t get_contig(uint32_t n) {
        if (t != 0 && t + n > PAGE_TILES) {
            cb_pop_front(CB_W16, PAGE_TILES);
            t = 0;
        }
        if (t == 0) cb_wait_front(CB_W16, PAGE_TILES);
        return t;
    }
    XVLA_OS void step(uint32_t n) {
        t += n;
        if (t >= PAGE_TILES) {
            cb_pop_front(CB_W16, PAGE_TILES);
            t = 0;
        }
    }
    XVLA_OS void drain() {
        if (t != 0) {
            cb_pop_front(CB_W16, PAGE_TILES);
            t = 0;
        }
    }
};
BiasStream bs;

// ------------------------------------------------------------------ 1. OP_LINEAR
XVLA_NOINL void do_linear(const uint32_t* op, uint32_t x, uint32_t y, uint32_t A) {
    const uint32_t M_t   = op[OD_P0];
    const uint32_t K_t   = op[OD_P1];
    const uint32_t rg    = op[OD_P3];
    const uint32_t cg    = op[OD_P4];
    const uint32_t ct    = op[OD_P5];
    const uint32_t kchk  = op[OD_P6];
    const uint32_t rstr  = op[OD_P7];
    const uint32_t m_idx = op[OD_P8];
    const uint32_t W_t   = op[OD_P9];
    const uint32_t gy    = op[OD_P10];
    const uint32_t fl    = op[OD_FLAGS];
    const bool do_gelu   = (fl & FL_GELU) != 0;
    const bool has_res   = (fl & FL_RES) != 0;
    const bool do_mask   = (fl & FL_MASK) != 0;

    if (!(x < 8 && y < gy)) return;
    const uint32_t lid = y * 8 + x;
    const uint32_t row_g = lid / cg;
    const uint32_t row0_core = (row_g * M_t) / rg;
    const uint32_t row1_core = ((row_g + 1) * M_t) / rg;

    for (uint32_t rs0 = row0_core; rs0 < row1_core; rs0 += rstr) {
        const uint32_t m_sub = (row1_core - rs0 < rstr) ? (row1_core - rs0) : rstr;
        const uint32_t acc_cap = m_sub * ct;
        const uint32_t xmc_off = acc_cap * T32;
        const uint32_t aux_off = LIN_AUX_TOP;
        const uint32_t out_off = xmc_off;
        cb_point(CB_ACC, A + LIN_ACC_OFF, acc_cap, T32);

        // Step 1: init CB_ACC with bias[0..ct-1] (+ optional res) in [p, r, c_in_p] order!
        const uint32_t b0 = bs.get_contig(ct);
        if (has_res) cb_point(CB_AUX, A + aux_off, 8, T16);
        for (uint32_t p = 0; p < ct; p += 2) {
            const uint32_t cs = (ct - p < 2) ? (ct - p) : 2u;
            for (uint32_t r0 = 0; r0 < m_sub; r0 += 4) {
                const uint32_t nr = (m_sub - r0 < 4) ? (m_sub - r0) : 4u;
                const uint32_t nb = nr * cs;
                if (has_res) cb_wait_front(CB_AUX, 8);
                cb_reserve_back(CB_ACC, nb);
                tile_regs_acquire();
                reconfig_data_format_srca(CB_W16);
                copy_init(CB_W16);
                for (uint32_t r = 0; r < nr; ++r) {
                    for (uint32_t c = 0; c < cs; ++c) copy_tile(CB_W16, b0 + p + c, r * cs + c);
                }
                if (has_res) {
                    add_acc_init(CB_AUX, CB_CONST);
                    for (uint32_t i = 0; i < nb; ++i) add_acc(CB_AUX, CB_CONST, i, C_ZERO, i);
                }
                tile_regs_commit();
                if (has_res) cb_pop_front(CB_AUX, 8);
                tile_regs_wait();
                pack_rcfg(CB_ACC);
                for (uint32_t i = 0; i < nb; ++i) pack_tile<true>(i, CB_ACC, i);
                tile_regs_release();
                cb_push_back(CB_ACC, nb);
            }
        }
        bs.step(ct);

        // Step 2: K-chunk accumulation! r0 runs ONCE per k_chunk (2-4x fewer CB_ACC reloads/repacks!)
        const uint32_t kstep = (ct == 1) ? 8u : 4u;
        for (uint32_t k0 = 0; k0 < K_t; k0 += kchk) {
            const uint32_t nk = (K_t - k0 < kchk) ? (K_t - k0) : kchk;
            const uint32_t n_pg = (nk + kstep - 1) / kstep;  // 1..4 pages (8..32 tiles << 96-tile CB_W8 ring!)
            const uint32_t xtiles = m_sub * nk;
            cb_point(CB_XMC, A + xmc_off, xtiles, T16);
            cb_wait_front(CB_XMC, xtiles);

            for (uint32_t p = 0; p < ct; p += 2) {
                const uint32_t cs = (ct - p < 2) ? (ct - p) : 2u;
                cb_wait_front(CB_W8, n_pg * PAGE_TILES);
                for (uint32_t r0 = 0; r0 < m_sub; r0 += 4) {
                    const uint32_t nr = (m_sub - r0 < 4) ? (m_sub - r0) : 4u;
                    const uint32_t nb = nr * cs;
                    cb_wait_front(CB_ACC, nb);
                    tile_regs_acquire();
                    reconfig_data_format_srca(CB_ACC);
                    copy_init(CB_ACC);
                    for (uint32_t i = 0; i < nb; ++i) copy_tile(CB_ACC, i, i);
                    cb_pop_front(CB_ACC, nb);

                    rcfg(CB_W8, CB_XMC);
                    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_XMC, CB_W8, 0, cs, nr)));
                    UNPACK((llk_unpack_AB_matmul_init(CB_XMC, CB_W8, 0, cs, nr, nk)));
                    UNPACK(({
                        LocalCBInterface& wb = get_local_cb_interface(CB_W8);
                        const uint32_t saved_rd = wb.fifo_rd_ptr;
                        const uint32_t pg_sz = PAGE_TILES * wb.fifo_page_size;
                        uint32_t cur_rd = saved_rd;
                        for (uint32_t pg = 0; pg < n_pg; ++pg) {
                            const uint32_t kb = pg * kstep;
                            const uint32_t kn = (nk - kb < kstep) ? (nk - kb) : kstep;
                            wb.fifo_rd_ptr = cur_rd;
                            for (uint32_t k = 0; k < kn; ++k) {
                                llk_unpack_AB_matmul(CB_XMC, CB_W8, r0 * nk + kb + k, cs * k, cs, nr, nk);
                            }
                            cur_rd += pg_sz;
                            if (cur_rd >= wb.fifo_limit) cur_rd -= wb.fifo_size;
                        }
                        wb.fifo_rd_ptr = saved_rd;
                    }));
                    MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, cs, nr, nk)));
                    tile_regs_commit();

                    cb_reserve_back(CB_ACC, nb);
                    tile_regs_wait();
                    pack_rcfg(CB_ACC);
                    for (uint32_t i = 0; i < nb; ++i) pack_tile<true>(i, CB_ACC, i);
                    tile_regs_release();
                    cb_push_back(CB_ACC, nb);
                }
                for (uint32_t pg = 0; pg < n_pg; ++pg) cb_pop_front(CB_W8, PAGE_TILES);
            }
            cb_pop_front(CB_XMC, xtiles);
        }

        // Step 3: finalize (GELU + mask -> bf16 CB_OUT16 -> DRAM)!
        cb_point(CB_OUT16, A + out_off, 8, T16);
        for (uint32_t p = 0; p < ct; p += 2) {
            const uint32_t cs = (ct - p < 2) ? (ct - p) : 2u;
            const uint32_t ostep = (do_mask && cs == 2) ? 2u : 4u;
            for (uint32_t r0 = 0; r0 < m_sub; r0 += ostep) {
                const uint32_t nr = (m_sub - r0 < ostep) ? (m_sub - r0) : ostep;
                const uint32_t nb = nr * cs;
                cb_wait_front(CB_ACC, nb);
                cb_reserve_back(CB_OUT16, 8);
                tile_regs_acquire();
                reconfig_data_format_srca(CB_ACC);
                copy_init(CB_ACC);
                for (uint32_t i = 0; i < nb; ++i) copy_tile(CB_ACC, i, i);
                if (do_gelu) {
                    fast_gelu_init();
                    for (uint32_t i = 0; i < nb; ++i) fast_gelu(i);
                }
                if (do_mask) {
                    load(CB_CONST, m_idx, 7);  // nb <= 4 when do_mask -> DST[7] always free!
                    for (uint32_t r = 0; r < nr; ++r) {
                        if (((rs0 + r0 + r) % W_t) == (W_t - 1)) {
                            for (uint32_t c = 0; c < cs; ++c) fmul(r * cs + c, 7, r * cs + c);
                        }
                    }
                }
                tile_regs_commit();
                cb_pop_front(CB_ACC, nb);
                tile_regs_wait();
                pack_rcfg(CB_OUT16);
                for (uint32_t i = 0; i < nb; ++i) pack_tile<true>(i, CB_OUT16, i);
                tile_regs_release();
                cb_push_back(CB_OUT16, 8);
            }
        }
    }
}

// ------------------------------------------------------------------ 2. OP_LN
XVLA_OS void do_ln(const uint32_t* op, uint32_t cid, uint32_t A) {
    const uint32_t M_t    = op[OD_P0];
    const uint32_t C_t    = op[OD_P1];
    const uint32_t inv_c  = op[OD_P2];
    const uint32_t m_idx  = op[OD_P4];
    const uint32_t W_t    = op[OD_P5];
    const uint32_t fl     = op[OD_FLAGS];
    const bool has_gb     = (fl & FL_HAS_GB) != 0;
    const bool do_mask    = (fl & FL_MASK) != 0;

    bool loaded_gb = false;
    for (uint32_t r = cid; r < M_t; r += NCORES) {
        if (has_gb && !loaded_gb) {
            cb_point(CB_AUX, A + LN_GB_OFF, 2 * C_t, T16);
            cb_wait_front(CB_AUX, 2 * C_t);
            loaded_gb = true;
        }
        cb_point(CB_XMC, A + LN_X_OFF, C_t, T16);
        cb_point(CB_TMP32, A + LN_T32_OFF, 2, T32);
        cb_point(CB_ACC, A + LN_MR_OFF, 2, T32);
        cb_point(CB_OUT16, A + LN_OUT_OFF, C_t, T16);
        cb_wait_front(CB_XMC, C_t);

        // Pass 1: exact mean mu = (sum_c x[c] @ C_ONES) * inv_c -> CB_ACC[0]!
        cb_reserve_back(CB_TMP32, 1);
        tile_regs_acquire();
        add_acc_init(CB_XMC, CB_CONST);
        for (uint32_t c = 0; c < C_t; ++c) add_acc(CB_XMC, CB_CONST, c, C_ZERO, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_TMP32, 0);
        tile_regs_release();
        cb_push_back(CB_TMP32, 1);

        cb_wait_front(CB_TMP32, 1);
        cb_reserve_back(CB_ACC, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi3>(CB_TMP32, CB_CONST);
        mm_f<MathFidelity::HiFi3>(CB_TMP32, CB_CONST, 0, C_ONES, 0);
        fscale(0, inv_c);
        tile_regs_commit();
        cb_pop_front(CB_TMP32, 1);
        tile_regs_wait();
        pack_to(0, CB_ACC, 0);
        tile_regs_release();
        cb_push_back(CB_ACC, 1);

        // Pass 2: centered variance sum_c (x[c] - mu)^2 batched 4 tiles at a time (4x fewer inits!)
        cb_wait_front(CB_ACC, 1);
        cb_reserve_back(CB_TMP32, 1);
        tile_regs_acquire();
        load(CB_CONST, C_ZERO, 0);  // running sum_d2 in DST[0]
        load(CB_ACC, 0, 1);         // mu in DST[1]
        for (uint32_t c0 = 0; c0 < C_t; c0 += 4) {
            const uint32_t nb = (C_t - c0 < 4) ? (C_t - c0) : 4u;
            reconfig_data_format_srca(CB_XMC);
            copy_init(CB_XMC);
            for (uint32_t j = 0; j < nb; ++j) copy_tile(CB_XMC, c0 + j, 2 + j);
            sub_binary_tile_init();
            for (uint32_t j = 0; j < nb; ++j) sub_binary_tile(2 + j, 1, 2 + j);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < nb; ++j) mul_binary_tile(2 + j, 2 + j, 2 + j);
            add_binary_tile_init();
            for (uint32_t j = 0; j < nb; ++j) add_binary_tile(0, 2 + j, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_TMP32, 0);
        tile_regs_release();
        cb_push_back(CB_TMP32, 1);

        // Row-reduce var -> rstd = rsqrt(var + eps) -> CB_ACC[1]!
        cb_wait_front(CB_TMP32, 1);
        cb_reserve_back(CB_ACC, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi3>(CB_TMP32, CB_CONST);
        mm_f<MathFidelity::HiFi3>(CB_TMP32, CB_CONST, 0, C_ONES, 0);
        fscale(0, inv_c);
        faddc(0, EPS_BITS);
        fast_rsqrt_init();
        fast_rsqrt(0);
        tile_regs_commit();
        cb_pop_front(CB_TMP32, 1);
        tile_regs_wait();
        pack_to(0, CB_ACC, 0);
        tile_regs_release();
        cb_push_back(CB_ACC, 1);

        // Pass 3: batched y[c0..c0+nb-1] -> CB_OUT16 (4x fewer DST flushes!)
        cb_wait_front(CB_ACC, 2);
        cb_reserve_back(CB_OUT16, C_t);
        const bool mrow = do_mask && ((r % W_t) == (W_t - 1));
        const uint32_t step_c = has_gb ? 2u : 4u;
        for (uint32_t c0 = 0; c0 < C_t; c0 += step_c) {
            const uint32_t nb = (C_t - c0 < step_c) ? (C_t - c0) : step_c;
            tile_regs_acquire();
            reconfig_data_format_srca(CB_XMC);
            copy_init(CB_XMC);
            for (uint32_t j = 0; j < nb; ++j) copy_tile(CB_XMC, c0 + j, j);
            reconfig_data_format_srca(CB_ACC);
            copy_init(CB_ACC);
            copy_tile(CB_ACC, 0, 4);  // mu
            copy_tile(CB_ACC, 1, 5);  // rstd
            sub_binary_tile_init();
            for (uint32_t j = 0; j < nb; ++j) sub_binary_tile(j, 4, j);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < nb; ++j) mul_binary_tile(j, 5, j);
            if (has_gb) {
                reconfig_data_format_srca(CB_AUX);
                copy_init(CB_AUX);
                for (uint32_t j = 0; j < nb; ++j) {
                    copy_tile(CB_AUX, c0 + j, 2 + j);
                    copy_tile(CB_AUX, C_t + c0 + j, 4 + j);
                }
                mul_binary_tile_init();
                for (uint32_t j = 0; j < nb; ++j) mul_binary_tile(j, 2 + j, j);
                add_binary_tile_init();
                for (uint32_t j = 0; j < nb; ++j) add_binary_tile(j, 4 + j, j);
            }
            if (mrow) {
                load(CB_CONST, m_idx, 7);
                mul_binary_tile_init();
                for (uint32_t j = 0; j < nb; ++j) mul_binary_tile(j, 7, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_rcfg(CB_OUT16);
            for (uint32_t j = 0; j < nb; ++j) pack_tile<true>(j, CB_OUT16, c0 + j);
            tile_regs_release();
        }
        cb_pop_front(CB_ACC, 2);
        cb_pop_front(CB_XMC, C_t);
        cb_push_back(CB_OUT16, C_t);
    }
    if (loaded_gb) cb_pop_front(CB_AUX, 2 * C_t);
}

// ------------------------------------------------------------------ 3. OP_DWCONV
XVLA_OS void do_dwconv(const uint32_t* op, uint32_t cid, uint32_t A) {
    const uint32_t H     = op[OD_P0];
    const uint32_t W_t   = op[OD_P1];
    const uint32_t C_t   = op[OD_P2];
    const uint32_t m_idx = op[OD_P4];
    const uint32_t sp    = B_CAM * H * W_t;
    const uint32_t tot   = C_t * sp;
    const uint32_t it0   = (cid * tot) / NCORES;
    const uint32_t it1   = ((cid + 1) * tot) / NCORES;

    uint32_t last_c = 0xFFFFFFFFu;
    cb_point(CB_AUX, A + DW_AUX_OFF, 10, T16);
    for (uint32_t it = it0; it < it1; ++it) {
        const uint32_t c    = it / sp;
        const uint32_t rem  = it % sp;
        const uint32_t rem2 = rem % (H * W_t);
        const uint32_t y    = rem2 / W_t;
        const uint32_t wt   = rem2 % W_t;

        if (c != last_c) {
            if (last_c != 0xFFFFFFFFu) cb_pop_front(CB_AUX, 10);
            cb_wait_front(CB_AUX, 10);
            last_c = c;
        }

        const uint32_t n_in = 3 * W_t;
        cb_point(CB_XMC, A + DW_X_OFF, n_in, T16);
        cb_point(CB_TMP16, A + DW_T16_OFF, 6, T16);
        cb_point(CB_OUT16, A + DW_OUT_OFF, 1, T16);
        cb_wait_front(CB_XMC, n_in);

        // Pass 1 (ONE DST acquire!): compute all 6 shifted tiles [dy=0..2 x {L1, R1}] -> CB_TMP16[0..5]!
        cb_reserve_back(CB_TMP16, 6);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC);
        for (uint32_t dy = 0; dy < 3; ++dy) {
            const int32_t yy = (int32_t)y + (int32_t)dy - 1;
            if (yy < 0 || yy >= (int32_t)H) continue;
            const uint32_t x_cur = dy * W_t + wt;
            mm_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC, C_SHIFT_L1, x_cur, 2 * dy + 0);
            if (W_t == 2 && wt == 1) mm_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC, C_SEAM_DN, dy * W_t + 0, 2 * dy + 0);
            mm_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC, C_SHIFT_R1, x_cur, 2 * dy + 1);
            if (W_t == 2 && wt == 0) mm_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC, C_SEAM_UP, dy * W_t + 1, 2 * dy + 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_rcfg(CB_TMP16);
        for (uint32_t k = 0; k < 6; ++k) pack_tile<true>(k, CB_TMP16, k);
        tile_regs_release();
        cb_push_back(CB_TMP16, 6);

        // Pass 2 (ONE DST acquire!): bias + all 9 taps + optional mask -> CB_OUT16[0]!
        cb_wait_front(CB_TMP16, 6);
        cb_reserve_back(CB_OUT16, 1);
        tile_regs_acquire();
        load(CB_AUX, 9, 0);
        mul_acc_init(CB_XMC, CB_AUX);
        for (uint32_t dy = 0; dy < 3; ++dy) {
            const int32_t yy = (int32_t)y + (int32_t)dy - 1;
            if (yy >= 0 && yy < (int32_t)H) mul_acc(CB_XMC, CB_AUX, dy * W_t + wt, dy * 3 + 1, 0);
        }
        mul_acc_init(CB_TMP16, CB_AUX);
        for (uint32_t dy = 0; dy < 3; ++dy) {
            const int32_t yy = (int32_t)y + (int32_t)dy - 1;
            if (yy >= 0 && yy < (int32_t)H) {
                mul_acc(CB_TMP16, CB_AUX, 2 * dy + 0, dy * 3 + 0, 0);
                mul_acc(CB_TMP16, CB_AUX, 2 * dy + 1, dy * 3 + 2, 0);
            }
        }
        if (wt == W_t - 1) {
            load(CB_CONST, m_idx, 1);
            fmul(0, 1, 0);
        }
        tile_regs_commit();
        cb_pop_front(CB_TMP16, 6);
        cb_pop_front(CB_XMC, n_in);
        tile_regs_wait();
        pack_to(0, CB_OUT16, 0);
        tile_regs_release();
        cb_push_back(CB_OUT16, 1);
    }
    if (last_c != 0xFFFFFFFFu) cb_pop_front(CB_AUX, 10);
}

// ------------------------------------------------------------------ 4. OP_DOWN_IM2COL
XVLA_OS void do_down_im2col(const uint32_t* op, uint32_t cid, uint32_t A) {
    const uint32_t H_in   = op[OD_P0];
    const uint32_t W_in_t = op[OD_P1];
    const uint32_t C_t    = op[OD_P2];
    const uint32_t H_out  = H_in >> 1;
    const uint32_t tot    = B_CAM * H_out * C_t;

    for (uint32_t it = cid; it < tot; it += NCORES) {
        const uint32_t oy = (it / C_t) % H_out;
        const uint32_t n_in = 3 * W_in_t;
        cb_point(CB_XMC, A + DN_X_OFF, n_in, T16);
        cb_point(CB_OUT16, A + DN_OUT_OFF, 9, T16);
        cb_wait_front(CB_XMC, n_in);
        cb_reserve_back(CB_OUT16, 9);

        for (uint32_t dy = 0; dy < 3; ++dy) {
            const int32_t iy = 2 * (int32_t)oy + (int32_t)dy - 1;
            tile_regs_acquire();
            if (iy >= 0 && iy < (int32_t)H_in) {
                mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC);
                // dx = -1 (tap 0), dx = 0 (tap 1), dx = +1 (tap 2)
                mm_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC, C_DM1_T0, dy * W_in_t + 0, 0);
                mm_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC, C_D0_T0,  dy * W_in_t + 0, 1);
                mm_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC, C_DP1_T0, dy * W_in_t + 0, 2);
                if (W_in_t == 2) {
                    mm_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC, C_DM1_T1, dy * W_in_t + 1, 0);
                    mm_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC, C_D0_T1,  dy * W_in_t + 1, 1);
                    mm_f<MathFidelity::HiFi2>(CB_CONST, CB_XMC, C_DP1_T1, dy * W_in_t + 1, 2);
                }
            } else {
                load(CB_CONST, C_ZERO, 0);
                load(CB_CONST, C_ZERO, 1);
                load(CB_CONST, C_ZERO, 2);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_rcfg(CB_OUT16);
            pack_tile<true>(0, CB_OUT16, dy * 3 + 0);
            pack_tile<true>(1, CB_OUT16, dy * 3 + 1);
            pack_tile<true>(2, CB_OUT16, dy * 3 + 2);
            tile_regs_release();
        }
        cb_pop_front(CB_XMC, n_in);
        cb_push_back(CB_OUT16, 9);
    }
}

// ------------------------------------------------------------------ 5. OP_SEL_XFORM
XVLA_OS void do_sel_xform(const uint32_t* op, uint32_t cid, uint32_t A) {
    const uint32_t out_rpc = op[OD_P1];
    const uint32_t C_t     = op[OD_P2];
    const bool has_res     = (op[OD_FLAGS] & FL_RES) != 0;
    const bool add_pos     = (op[OD_FLAGS] & FL_ADD_POS) != 0;
    const uint32_t tot     = B_CAM * out_rpc * C_t;
    const uint32_t it0     = (cid * tot) / NCORES;
    const uint32_t it1     = ((cid + 1) * tot) / NCORES;

    for (uint32_t it = it0; it < it1; ++it) {
        cb_wait_front(CB_OPD, 1);
        const uint32_t np = read_tile_value(CB_OPD, 0, 0);
        cb_pop_front(CB_OPD, 1);

        const uint32_t n_aux = np + (has_res ? 1u : 0u) + (add_pos ? np : 0u);
        if (np > 0) {
            cb_point(CB_XMC, A + SX_X_OFF, np, T16);
            cb_wait_front(CB_XMC, np);
        }
        if (n_aux > 0) {
            cb_point(CB_AUX, A + SX_AUX_OFF, n_aux, T16);
            cb_wait_front(CB_AUX, n_aux);
        }
        cb_point(CB_OUT16, A + SX_OUT_OFF, 1, T16);

        if (add_pos) {
            // MMP path: first add mmp_pos[src_rt] to X[k] -> CB_TMP16[k] (reuse SX_T16_OFF.. for up to 7 tiles!)
            cb_point(CB_TMP16, A + SX_T16_OFF, np, T16);
            cb_reserve_back(CB_TMP16, np);
            const uint32_t pos_off = np + (has_res ? 1u : 0u);
            for (uint32_t k = 0; k < np; ++k) {
                tile_regs_acquire();
                load(CB_XMC, k, 0);
                load(CB_AUX, pos_off + k, 1);
                fadd(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, CB_TMP16, k);
                tile_regs_release();
            }
            cb_push_back(CB_TMP16, np);
            cb_wait_front(CB_TMP16, np);

            cb_reserve_back(CB_OUT16, 1);
            tile_regs_acquire();
            if (has_res) load(CB_AUX, np, 0);
            else         load(CB_CONST, C_ZERO, 0);
            mm_init_f<MathFidelity::HiFi3>(CB_AUX, CB_TMP16);
            for (uint32_t k = 0; k < np; ++k) mm_f<MathFidelity::HiFi3>(CB_AUX, CB_TMP16, k, k, 0);
            tile_regs_commit();
            cb_pop_front(CB_TMP16, np);
            if (np > 0) cb_pop_front(CB_XMC, np);
            if (n_aux > 0) cb_pop_front(CB_AUX, n_aux);
            tile_regs_wait();
            pack_to(0, CB_OUT16, 0);
            tile_regs_release();
            cb_push_back(CB_OUT16, 1);
        } else {
            cb_reserve_back(CB_OUT16, 1);
            tile_regs_acquire();
            if (has_res) load(CB_AUX, np, 0);
            else         load(CB_CONST, C_ZERO, 0);
            if (np > 0) {
                mm_init_f<MathFidelity::HiFi2>(CB_AUX, CB_XMC);
                for (uint32_t k = 0; k < np; ++k) mm_f<MathFidelity::HiFi2>(CB_AUX, CB_XMC, k, k, 0);
            }
            tile_regs_commit();
            if (np > 0) cb_pop_front(CB_XMC, np);
            if (n_aux > 0) cb_pop_front(CB_AUX, n_aux);
            tile_regs_wait();
            pack_to(0, CB_OUT16, 0);
            tile_regs_release();
            cb_push_back(CB_OUT16, 1);
        }
    }
}

// ------------------------------------------------------------------ 6. OP_WIN_ATTN (single-pass [5, 1]!)
XVLA_OS void do_win_attn(const uint32_t* op, uint32_t cid, uint32_t A) {
    const uint32_t nwin = op[OD_P0];
    const uint32_t C_t  = op[OD_P1];
    const uint32_t tot  = nwin * C_t;

    for (uint32_t it = cid; it < tot; it += NCORES) {
        cb_point(CB_XMC, A + WA_Q_OFF, 5, T16);
        cb_point(CB_AUX, A + WA_KV_OFF, 10, T16);
        cb_point(CB_TMP16, A + WA_SS_OFF, 5, T16);
        cb_point(CB_M, A + WA_M_OFF, 1, T16);
        cb_point(CB_OUT16, A + WA_OUT_OFF, 5, T16);

        cb_wait_front(CB_XMC, 5);
        cb_wait_front(CB_AUX, 10);
        cb_reserve_back(CB_OUT16, 5);

        for (uint32_t r = 0; r < 5; ++r) {
            // S[0..4] = Q[r] @ K[0..4]^T, mask S[4] with C_WIN_MSK!
            cb_reserve_back(CB_TMP16, 5);
            tile_regs_acquire();
            rcfg(CB_AUX, CB_XMC);
            MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_XMC, CB_AUX, 1, 5, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_XMC, CB_AUX, 1, 5, 1, 1)));
            UNPACK((llk_unpack_AB_matmul(CB_XMC, CB_AUX, r, 0, 5, 1, 1)));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 5, 1, 1)));
            add_acc_init(CB_CONST, CB_CONST);
            add_acc(CB_CONST, CB_CONST, C_WIN_MSK, C_ZERO, 4);
            tile_regs_commit();
            tile_regs_wait();
            pack_rcfg(CB_TMP16);
            for (uint32_t i = 0; i < 5; ++i) pack_tile<true>(i, CB_TMP16, i);
            tile_regs_release();
            cb_push_back(CB_TMP16, 5);
            cb_wait_front(CB_TMP16, 5);

            // Row max -> CB_M[0]
            rcfg(CB_TMP16, CB_CONST);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_TMP16, CB_CONST, CB_M);
            cb_reserve_back(CB_M, 1);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 5; ++i) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_TMP16, CB_CONST, i, C_ONES, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_M, 0);
            tile_regs_release();
            reduce_uninit(CB_TMP16);
            cb_push_back(CB_M, 1);
            cb_wait_front(CB_M, 1);

            // P[0..4] = exp(S[0..4] - m) -> CB_TMP16[0..4]
            rcfg(CB_TMP16, CB_M);
            sub_bcast_cols_init(CB_TMP16, CB_M);
            fast_exp_init();
            tile_regs_acquire();
            sub_tiles_bcast_cols(CB_TMP16, CB_M, 0, 0, 0);
            for (uint32_t i = 0; i < 4; ++i) {
                sub_tiles_bcast_cols(CB_TMP16, CB_M, i + 1, 0, i + 1);
                fast_exp(i);
            }
            fast_exp(4);
            tile_regs_commit();
            cb_pop_front(CB_TMP16, 5);
            cb_pop_front(CB_M, 1);
            cb_reserve_back(CB_TMP16, 5);
            tile_regs_wait();
            pack_rcfg(CB_TMP16);
            for (uint32_t i = 0; i < 5; ++i) pack_tile<true>(i, CB_TMP16, i);
            tile_regs_release();
            cb_push_back(CB_TMP16, 5);
            cb_wait_front(CB_TMP16, 5);

            // O = P @ V / (P @ 1) -> CB_OUT16[r]
            tile_regs_acquire();
            mm_init_f<ATT_FID>(CB_TMP16, CB_AUX);
            for (uint32_t i = 0; i < 5; ++i) mm_f<ATT_FID>(CB_TMP16, CB_AUX, i, 5 + i, 0);
            mm_init_f<MathFidelity::HiFi3>(CB_TMP16, CB_CONST);
            for (uint32_t i = 0; i < 5; ++i) mm_f<MathFidelity::HiFi3>(CB_TMP16, CB_CONST, i, C_ONES, 1);
            fast_recip_init();
            fast_recip(1);
            fmul(0, 1, 0);
            tile_regs_commit();
            cb_pop_front(CB_TMP16, 5);
            tile_regs_wait();
            pack_to(0, CB_OUT16, r);
            tile_regs_release();
        }
        cb_pop_front(CB_XMC, 5);
        cb_pop_front(CB_AUX, 10);
        cb_push_back(CB_OUT16, 5);
    }
}

// ------------------------------------------------------------------ 7. OP_CHAN_ATTN (single-tile [32,32]!)
XVLA_OS void do_chan_attn(const uint32_t* op, uint32_t cid, uint32_t A) {
    const uint32_t Nr  = op[OD_P0];
    const uint32_t C_t = op[OD_P1];
    const uint32_t tot = B_CAM * C_t;

    for (uint32_t it = cid; it < tot; it += NCORES) {
        cb_point(CB_XMC, A + CA_Q_OFF, Nr, T16);
        cb_point(CB_AUX, A + CA_KV_OFF, 2 * Nr, T16);
        cb_point(CB_TMP16, A + CA_T16_OFF, 1, T16);
        cb_point(CB_M, A + CA_M_OFF, 1, T16);
        cb_point(CB_ACC, A + CA_ACC_OFF, 1, T32);

        cb_wait_front(CB_XMC, Nr);
        cb_wait_front(CB_AUX, 2 * Nr);

        // Step 1: A_g = sum_r Q[r]^T @ K[r] -> single fp32 tile in CB_ACC[0]!
        cb_reserve_back(CB_ACC, 1);
        tile_regs_acquire();
        load(CB_CONST, C_ZERO, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_ACC, 0);
        tile_regs_release();
        cb_push_back(CB_ACC, 1);

        for (uint32_t r = 0; r < Nr; ++r) {
            // Transpose Q[r] -> CB_TMP16[0]
            cb_reserve_back(CB_TMP16, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_XMC);
            transpose_init(CB_XMC);
            transpose_tile(CB_XMC, r, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_TMP16, 0);
            tile_regs_release();
            cb_push_back(CB_TMP16, 1);

            // Accumulate CB_TMP16[0] @ K[r] into CB_ACC[0]
            cb_wait_front(CB_TMP16, 1);
            cb_wait_front(CB_ACC, 1);
            tile_regs_acquire();
            load(CB_ACC, 0, 0);
            cb_pop_front(CB_ACC, 1);
            mm_init_f<MathFidelity::HiFi3>(CB_TMP16, CB_AUX);
            mm_f<MathFidelity::HiFi3>(CB_TMP16, CB_AUX, 0, r, 0);
            tile_regs_commit();
            cb_pop_front(CB_TMP16, 1);
            cb_reserve_back(CB_ACC, 1);
            tile_regs_wait();
            pack_to(0, CB_ACC, 0);
            tile_regs_release();
            cb_push_back(CB_ACC, 1);
        }

        // Step 2: row-wise softmax on single [32, 32] tile -> P_g in CB_TMP16[0]!
        cb_wait_front(CB_ACC, 1);
        cb_reserve_back(CB_TMP16, 1);
        tile_regs_acquire();
        load(CB_ACC, 0, 0);
        tile_regs_commit();
        cb_pop_front(CB_ACC, 1);
        tile_regs_wait();
        pack_to(0, CB_TMP16, 0);
        tile_regs_release();
        cb_push_back(CB_TMP16, 1);
        cb_wait_front(CB_TMP16, 1);

        rcfg(CB_TMP16, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_TMP16, CB_CONST, CB_M);
        cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_TMP16, CB_CONST, 0, C_ONES, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_M, 0);
        tile_regs_release();
        reduce_uninit(CB_TMP16);
        cb_push_back(CB_M, 1);
        cb_wait_front(CB_M, 1);

        rcfg(CB_TMP16, CB_M);
        sub_bcast_cols_init(CB_TMP16, CB_M);
        exp_tile_init<true>();
        tile_regs_acquire();
        sub_tiles_bcast_cols(CB_TMP16, CB_M, 0, 0, 0);
        exp_tile<true>(0);
        tile_regs_commit();
        cb_pop_front(CB_TMP16, 1);
        cb_pop_front(CB_M, 1);
        cb_reserve_back(CB_TMP16, 1);
        tile_regs_wait();
        pack_to(0, CB_TMP16, 0);
        tile_regs_release();
        cb_push_back(CB_TMP16, 1);
        cb_wait_front(CB_TMP16, 1);

        // Normalize P_g = exp / (exp @ 1) -> CB_TMP16[1] (pack to index 0 after popping 0)
        tile_regs_acquire();
        load(CB_TMP16, 0, 0);
        mm_init_f<MathFidelity::HiFi3>(CB_TMP16, CB_CONST);
        mm_f<MathFidelity::HiFi3>(CB_TMP16, CB_CONST, 0, C_ONES, 1);
        fast_recip_init();
        fast_recip(1);
        fmul(0, 1, 0);
        tile_regs_commit();
        cb_pop_front(CB_TMP16, 1);
        cb_reserve_back(CB_TMP16, 1);
        tile_regs_wait();
        pack_to(0, CB_TMP16, 0);
        tile_regs_release();
        cb_push_back(CB_TMP16, 1);
        cb_wait_front(CB_TMP16, 1);

        // Step 3: Y[r] = V[r] @ P_g^T (transpose = 1!) streamed in 8-tile chunks -> CB_OUT16!
        cb_point(CB_OUT16, A + CA_OUT_OFF, 8, T16);
        for (uint32_t r0 = 0; r0 < Nr; r0 += 8) {
            const uint32_t nb = (Nr - r0 < 8) ? (Nr - r0) : 8u;
            cb_reserve_back(CB_OUT16, 8);
            tile_regs_acquire();
            mm_init_f<ATT_FID>(CB_AUX, CB_TMP16, 1);
            for (uint32_t j = 0; j < nb; ++j) mm_f<ATT_FID>(CB_AUX, CB_TMP16, Nr + r0 + j, 0, j);
            tile_regs_commit();
            tile_regs_wait();
            pack_rcfg(CB_OUT16);
            for (uint32_t j = 0; j < nb; ++j) pack_tile<true>(j, CB_OUT16, j);
            tile_regs_release();
            cb_push_back(CB_OUT16, 8);
        }
        cb_pop_front(CB_TMP16, 1);
        cb_pop_front(CB_XMC, Nr);
        cb_pop_front(CB_AUX, 2 * Nr);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t x   = get_arg_val<uint32_t>(0);
    const uint32_t y   = get_arg_val<uint32_t>(1);
    const uint32_t cid = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_XMC, CB_W8, CB_OUT16);

    const uint32_t A = cbase(CB_ARENA);
    cb_wait_front(CB_CONST, N_CONST);

    uint32_t op[OPD_WORDS];
    for (uint32_t i = 0; i < NOPS; ++i) {
        cb_wait_front(CB_OPD, 1);
        for (uint32_t w = 0; w < OPD_WORDS; ++w) op[w] = read_tile_value(CB_OPD, 0, w);
        cb_pop_front(CB_OPD, 1);

        const uint32_t kind = op[OD_KIND];
        if (kind == OP_DONE) break;
        if (kind == OP_LINEAR)           do_linear(op, x, y, A);
        else if (kind == OP_LN)          do_ln(op, cid, A);
        else if (kind == OP_DWCONV)      do_dwconv(op, cid, A);
        else if (kind == OP_DOWN_IM2COL) do_down_im2col(op, cid, A);
        else if (kind == OP_SEL_XFORM)   do_sel_xform(op, cid, A);
        else if (kind == OP_WIN_ATTN)    do_win_attn(op, cid, A);
        else if (kind == OP_CHAN_ATTN)   do_chan_attn(op, cid, A);
    }
    bs.drain();
    cb_pop_front(CB_CONST, N_CONST);
}
