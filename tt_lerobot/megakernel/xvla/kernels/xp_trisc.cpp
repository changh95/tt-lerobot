// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (XVLA_PREFIX) TRISC:
//   - 12-Layer Post-LN Florence-2 BART Encoder (BT <= 4 rows -> SINGLE ROW_MOP block per matmul!)
//   - Single-pass FlashAttention on 16 R_Q0 cores (zero online-softmax chunking!)
//   - Fused vlm_proj + aux_visual_proj + SoftPromptedTransformer pos_emb -> DRAM x_ctx!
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
#include "xp_defs.hpp"

using namespace xvla;
using namespace xp;

namespace {

constexpr uint32_t BT = get_compile_time_arg_val(CT_BT);
constexpr uint32_t TXT_T = get_compile_time_arg_val(CT_TXT_T);
constexpr uint32_t NAUX = get_compile_time_arg_val(CT_NAUX);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t IN0_PAGES = BT * D_T;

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
ALWI void fast_recip_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>(sfpu::xvla_recip_fast_init)); }
ALWI void fast_recip(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, xvla_recip_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
ALWI void fast_rsqrt_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::xvla_rsqrt_fast_init)); }
ALWI void fast_rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, xvla_rsqrt_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}

template <MathFidelity FID>
XVLA_NOINL void mm_init_f(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
template <MathFidelity FID>
XVLA_NOINL void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst)));
}

XVLA_NOINL void add_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::LoFi>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
XVLA_NOINL void add_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}

XVLA_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
XVLA_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
XVLA_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
XVLA_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
XVLA_NOINL void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
XVLA_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Page-aligned bf16 stream (every 2-tile pair sits cleanly inside a single 8-tile page!)
struct VecStream {
    uint32_t t = 0;
    ALWI uint32_t get() {
        if (t == 0) cb_wait_front(CB_W16, PAGE_TILES);
        return t;
    }
    ALWI void step(uint32_t n) {
        t += n;
        if (t >= PAGE_TILES) {
            cb_pop_front(CB_W16, PAGE_TILES);
            t = 0;
        }
    }
    ALWI void drain() {
        if (t != 0) {
            cb_pop_front(CB_W16, PAGE_TILES);
            t = 0;
        }
    }
};
VecStream vs;

// Single-block ct=2, rt=BT (<=4) ROW_MOP matmul over K=32 (wrap-safe across 96-tile CB_W8 ring!)
XVLA_NOINL void mm_k32_ct2(uint32_t out_cb, bool do_gelu, bool pack_k_dt) {
    const uint32_t b0 = vs.get();
    const uint32_t b1 = b0 + 1;
    cb_wait_front(CB_W8, 64);
    cb_reserve_back(out_cb, BT * 2);

    tile_regs_acquire();
    reconfig_data_format_srca(CB_W16);
    copy_init(CB_W16);
    for (uint32_t r = 0; r < BT; ++r) {
        copy_tile(CB_W16, b0, 2 * r + 0);
        copy_tile(CB_W16, b1, 2 * r + 1);
    }
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, BT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, BT, D_T)));
    UNPACK(({
        LocalCBInterface& wb = get_local_cb_interface(CB_W8);
        const uint32_t saved_rd = wb.fifo_rd_ptr;
        const uint32_t half_sz = 32 * wb.fifo_page_size;
        const uint32_t rd1 = (saved_rd + half_sz >= wb.fifo_limit)
                                 ? (wb.fifo_limit - wb.fifo_size)
                                 : (saved_rd + half_sz);
        for (uint32_t k = 0; k < 16; ++k) {
            llk_unpack_AB_matmul(CB_IN0, CB_W8, k, 2 * k, 2, BT, D_T);
        }
        wb.fifo_rd_ptr = rd1;
        for (uint32_t k = 0; k < 16; ++k) {
            llk_unpack_AB_matmul(CB_IN0, CB_W8, 16 + k, 2 * k, 2, BT, D_T);
        }
        wb.fifo_rd_ptr = saved_rd;
    }));
    MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 2, BT, D_T)));
    if (do_gelu) {
        fast_gelu_init();
        for (uint32_t i = 0; i < 2 * BT; ++i) fast_gelu(i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out_cb);
    if (pack_k_dt) {
        for (uint32_t r = 0; r < BT; ++r) {
            pack_tile<true>(2 * r + 0, out_cb, 0 * BT + r);
            pack_tile<true>(2 * r + 1, out_cb, 1 * BT + r);
        }
    } else {
        for (uint32_t r = 0; r < BT; ++r) {
            pack_tile<true>(2 * r + 0, out_cb, 2 * r + 0);
            pack_tile<true>(2 * r + 1, out_cb, 2 * r + 1);
        }
    }
    tile_regs_release();
    cb_pop_front(CB_W8, 32);
    cb_pop_front(CB_W8, 32);
    cb_pop_front(CB_IN0, IN0_PAGES);
    vs.step(2);
    cb_push_back(out_cb, BT * 2);
}

// ------------------------------------------------------------------ 4-way Tree LN (R_PHUB + R_HSTAT)
XVLA_OS void run_phub(uint32_t A) {
    const uint32_t sum_a = cbase(CB_IN0);
    const uint32_t sto_a = A + LN_STO_OFF;
    for (uint32_t k = 0; k < 2 * N_L + 1; ++k) {
        cb_point(CB_SUM, sum_a, 8 * BT, T32);
        cb_point(CB_STO, sto_a, BT, T32);
        cb_wait_front(CB_SUM, 8 * BT);
        cb_reserve_back(CB_STO, BT);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi3>(CB_SUM, CB_CONST);
        for (uint32_t o = 0; o < 8; ++o) {
            for (uint32_t r = 0; r < BT; ++r) {
                mm_f<MathFidelity::HiFi3>(CB_SUM, CB_CONST, o * BT + r, C_IDENT, r);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_STO);
        for (uint32_t r = 0; r < BT; ++r) pack_tile<true>(r, CB_STO, r);
        tile_regs_release();
        cb_pop_front(CB_SUM, 8 * BT);
        cb_push_back(CB_STO, BT);
    }
}

XVLA_OS void run_hstat() {
    const uint32_t sum_a = cbase(CB_IN0);
    for (uint32_t k = 0; k < 2 * N_L + 1; ++k) {
        cb_point(CB_SUM, sum_a, 4 * BT, T32);
        cb_wait_front(CB_SUM, 4 * BT);
        cb_reserve_back(CB_MR, 2 * BT);
        for (uint32_t r0 = 0; r0 < BT; r0 += 2) {
            const uint32_t nb = (BT - r0 < 2) ? (BT - r0) : 2u;
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi3>(CB_SUM, CB_CONST);
            for (uint32_t p = 0; p < 4; ++p) {
                for (uint32_t j = 0; j < nb; ++j) {
                    mm_f<MathFidelity::HiFi3>(CB_SUM, CB_CONST, p * BT + r0 + j, C_B0, 2 * j + 0);
                    mm_f<MathFidelity::HiFi3>(CB_SUM, CB_CONST, p * BT + r0 + j, C_B1, 2 * j + 1);
                }
            }
            for (uint32_t j = 0; j < nb; ++j) {
                fmul(2 * j + 0, 2 * j + 0, 4 + j);
                fsub(2 * j + 1, 4 + j, 2 * j + 1);
                faddc(2 * j + 1, EPS_BITS);
            }
            fast_rsqrt_init();
            for (uint32_t j = 0; j < nb; ++j) fast_rsqrt(2 * j + 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_MR);
            for (uint32_t j = 0; j < nb; ++j) {
                pack_tile<true>(2 * j + 0, CB_MR, r0 + j);
                pack_tile<true>(2 * j + 1, CB_MR, BT + r0 + j);
            }
            tile_regs_release();
        }
        cb_pop_front(CB_SUM, 4 * BT);
        cb_push_back(CB_MR, 2 * BT);
    }
}

// ------------------------------------------------------------------ Owner Post-LN (updates CB_XRES AND emits CB_XS!)
XVLA_NOINL void owner_postln(uint32_t A) {
    cb_wait_front(CB_XRES, BT);
    cb_point(CB_SUM, A + LN_SUM_OFF, 2, T32);
    cb_point(CB_STO, A + OWN_STO_OFF, BT, T32);
    cb_reserve_back(CB_STO, BT);
    for (uint32_t r = 0; r < BT; ++r) {
        cb_reserve_back(CB_SUM, 2);
        tile_regs_acquire();
        load(CB_XRES, r, 0);
        fmul(0, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SUM);
        pack_tile<true>(0, CB_SUM, 0);
        pack_tile<true>(1, CB_SUM, 1);
        tile_regs_release();
        cb_push_back(CB_SUM, 2);

        cb_wait_front(CB_SUM, 2);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi3>(CB_SUM, CB_CONST);
        mm_f<MathFidelity::HiFi3>(CB_SUM, CB_CONST, 0, C_L0, 0);
        mm_f<MathFidelity::HiFi3>(CB_SUM, CB_CONST, 1, C_L1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_STO, r);
        tile_regs_release();
        cb_pop_front(CB_SUM, 2);
    }
    cb_push_back(CB_STO, BT);

    // Wait [mu(BT), rstd(BT)] + stream [gamma, beta] from CB_W16 -> y = (x - mu)*rstd*gamma + beta -> BOTH CB_XRES & CB_XS!
    cb_wait_front(CB_MR, 2 * BT);
    const uint32_t g_idx = vs.get();
    const uint32_t b_idx = g_idx + 1;
    cb_point(CB_XS, A + OWN_XS_OFF, BT, T8);
    cb_reserve_back(CB_XS, BT);
    cb_reserve_back(CB_XRES, BT);
    for (uint32_t r = 0; r < BT; ++r) {
        tile_regs_acquire();
        load(CB_XRES, r, 0);
        load(CB_MR, r, 1);       // mu
        load(CB_MR, BT + r, 2);  // rstd
        load(CB_W16, g_idx, 3);  // gamma
        load(CB_W16, b_idx, 4);  // beta
        fsub(0, 1, 0);
        fmul(0, 2, 0);
        fmul(0, 3, 0);
        fadd(0, 4, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_XRES, r);
        pack_to(0, CB_XS, r);
        tile_regs_release();
    }
    cb_pop_front(CB_XRES, BT);
    cb_pop_front(CB_MR, 2 * BT);
    vs.step(2);
    cb_push_back(CB_XRES, BT);
    cb_push_back(CB_XS, BT);
}

XVLA_NOINL void owner_oproj_res() {
    cb_point(CB_CTX8, cbase(CB_IN0), IN0_PAGES, T8);
    cb_wait_front(CB_CTX8, IN0_PAGES);
    cb_wait_front(CB_W8, 32);
    cb_wait_front(CB_XRES, BT);
    cb_reserve_back(CB_XRES, BT);
    const uint32_t bo = vs.get();

    tile_regs_acquire();
    reconfig_data_format_srca(CB_XRES);
    copy_init(CB_XRES);
    for (uint32_t r = 0; r < BT; ++r) copy_tile(CB_XRES, r, r);
    add_acc_init(CB_W16, CB_CONST);
    for (uint32_t r = 0; r < BT; ++r) add_acc(CB_W16, CB_CONST, bo, C_ZERO, r);
    reconfig_data_format(CB_W8, CB_CTX8);
    MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_CTX8, CB_W8, 0, 1, BT)));
    UNPACK((llk_unpack_AB_matmul_init(CB_CTX8, CB_W8, 0, 1, BT, D_T)));
    UNPACK(({
        for (uint32_t k = 0; k < D_T; ++k) {
            llk_unpack_AB_matmul(CB_CTX8, CB_W8, k, k, 1, BT, D_T);
        }
    }));
    MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 1, BT, D_T)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < BT; ++r) pack_tile<true>(r, CB_XRES, r);
    tile_regs_release();

    cb_push_back(CB_XRES, BT);
    cb_pop_front(CB_XRES, BT);
    cb_pop_front(CB_W8, 32);
    cb_pop_front(CB_CTX8, IN0_PAGES);
    vs.step(2);
}

XVLA_NOINL void owner_fc2_reduce(uint32_t A) {
    cb_point(CB_RED, A + ML_RED_OFF, 8 * BT, T8);
    cb_wait_front(CB_RED, 8 * BT);
    cb_wait_front(CB_XRES, BT);
    cb_reserve_back(CB_XRES, BT);
    const uint32_t bf2 = vs.get();

    tile_regs_acquire();
    reconfig_data_format_srca(CB_XRES);
    copy_init(CB_XRES);
    for (uint32_t r = 0; r < BT; ++r) copy_tile(CB_XRES, r, r);
    add_acc_init(CB_W16, CB_CONST);
    for (uint32_t r = 0; r < BT; ++r) add_acc(CB_W16, CB_CONST, bf2, C_ZERO, r);
    add_acc_init(CB_RED, CB_CONST);
    for (uint32_t kg = 0; kg < 8; ++kg) {
        for (uint32_t r = 0; r < BT; ++r) add_acc(CB_RED, CB_CONST, kg * BT + r, C_ZERO, r);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_XRES);
    for (uint32_t r = 0; r < BT; ++r) pack_tile<true>(r, CB_XRES, r);
    tile_regs_release();

    cb_push_back(CB_XRES, BT);
    cb_pop_front(CB_XRES, BT);
    cb_pop_front(CB_RED, 8 * BT);
    vs.step(2);
}

// ------------------------------------------------------------------ Single-Pass Attention (BT <= 6!)
XVLA_NOINL void core_attn_single(uint32_t A) {
    constexpr uint32_t KV_V = BT * HD_T;
    cb_point(CB_SS, A + AT_SS_OFF, BT, T16);
    cb_point(CB_M, A + AT_M_OFF, 1, T16);
    cb_point(CB_CTXO, A + AT_CTXO_OFF, BT * HD_T, T8);

    cb_wait_front(CB_Q, BT * HD_T);
    cb_wait_front(CB_KV, 2 * BT * HD_T);
    cb_reserve_back(CB_CTXO, BT * HD_T);

    for (uint32_t r = 0; r < BT; ++r) {
        cb_reserve_back(CB_SS, BT);
        tile_regs_acquire();
        reconfig_data_format(CB_KV, CB_Q);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, BT, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, BT, 1, HD_T)));
        UNPACK(({
            for (uint32_t d = 0; d < HD_T; ++d) {
                llk_unpack_AB_matmul(CB_Q, CB_KV, r * HD_T + d, d * BT, BT, 1, HD_T);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, BT, 1, HD_T)));
        add_acc_init(CB_MSK, CB_CONST);
        for (uint32_t i = 0; i < BT; ++i) add_acc(CB_MSK, CB_CONST, i, C_ZERO, i);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_SS);
        for (uint32_t i = 0; i < BT; ++i) pack_tile<true>(i, CB_SS, i);
        tile_regs_release();
        cb_push_back(CB_SS, BT);
        cb_wait_front(CB_SS, BT);

        reconfig_data_format(CB_SS, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
        cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        for (uint32_t i = 0; i < BT; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, C_ONES, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_M, 0);
        tile_regs_release();
        reduce_uninit(CB_SS);
        cb_push_back(CB_M, 1);
        cb_wait_front(CB_M, 1);

        reconfig_data_format(CB_SS, CB_M);
        sub_bcast_cols_init(CB_SS, CB_M);
        exp_tile_init<true>();
        tile_regs_acquire();
        sub_tiles_bcast_cols(CB_SS, CB_M, 0, 0, 0);
        for (uint32_t i = 0; i < BT - 1; ++i) {
            sub_tiles_bcast_cols(CB_SS, CB_M, i + 1, 0, i + 1);
            exp_tile<true>(i);
        }
        exp_tile<true>(BT - 1);
        tile_regs_commit();
        cb_pop_front(CB_SS, BT);
        cb_reserve_back(CB_SS, BT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_SS);
        for (uint32_t i = 0; i < BT; ++i) pack_tile<true>(i, CB_SS, i);
        tile_regs_release();
        cb_push_back(CB_SS, BT);
        cb_wait_front(CB_SS, BT);
        cb_pop_front(CB_M, 1);

        tile_regs_acquire();
        reconfig_data_format(CB_KV, CB_SS);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV, 0, 2, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, 2, 1, BT)));
        UNPACK(({
            for (uint32_t i = 0; i < BT; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + i * HD_T, 2, 1, BT);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 2, 1, BT)));
        reconfig_data_format(CB_CONST, CB_SS);
        MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, BT)));
        UNPACK(({
            for (uint32_t i = 0; i < BT; ++i) {
                llk_unpack_AB_matmul(CB_SS, CB_CONST, i, C_ONES, 1, 1, BT);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(2, 1, 1, BT)));
        fast_recip_init();
        fast_recip(2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_CTXO);
        pack_tile<true>(0, CB_CTXO, r * HD_T + 0);
        pack_tile<true>(1, CB_CTXO, r * HD_T + 1);
        tile_regs_release();
        cb_pop_front(CB_SS, BT);
    }
    cb_push_back(CB_CTXO, BT * HD_T);
    cb_pop_front(CB_Q, BT * HD_T);
    cb_pop_front(CB_KV, 2 * BT * HD_T);
}

// ------------------------------------------------------------------ MLP + Epilogue Projections
XVLA_NOINL void core_mlp(uint32_t A) {
    cb_point(CB_H, A + ML_H_OFF, 2 * BT, T8);
    cb_point(CB_HG, A + ML_HG_OFF, 16 * BT, T8);
    cb_point(CB_DP, A + ML_DP_OFF, 4 * BT, T8);

    cb_wait_front(CB_IN0, IN0_PAGES);
    mm_k32_ct2(CB_H, true, false);

    cb_wait_front(CB_HG, 16 * BT);
    cb_reserve_back(CB_DP, 4 * BT);
    for (uint32_t pair = 0; pair < 2; ++pair) {
        cb_wait_front(CB_W8, 32);
        tile_regs_acquire();
        reconfig_data_format(CB_W8, CB_HG);
        MATH((llk_math_matmul_init<EXP_FID, MM_THROTTLE, true>(CB_HG, CB_W8, 0, 2, BT)));
        UNPACK((llk_unpack_AB_matmul_init(CB_HG, CB_W8, 0, 2, BT, 16)));
        UNPACK(({
            for (uint32_t k = 0; k < 16; ++k) {
                llk_unpack_AB_matmul(CB_HG, CB_W8, k, 2 * k, 2, BT, 16);
            }
        }));
        MATH((llk_math_matmul<EXP_FID, MM_THROTTLE, true>(0, 2, BT, 16)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_DP);
        for (uint32_t r = 0; r < BT; ++r) {
            pack_tile<true>(2 * r + 0, CB_DP, (pair * 2 + 0) * BT + r);
            pack_tile<true>(2 * r + 1, CB_DP, (pair * 2 + 1) * BT + r);
        }
        tile_regs_release();
        cb_pop_front(CB_W8, 32);
    }
    cb_push_back(CB_DP, 4 * BT);
    cb_pop_front(CB_HG, 16 * BT);
}

XVLA_NOINL void owner_proj_to_q(uint32_t icb, uint32_t nr, uint32_t A) {
    cb_point(CB_IN16, A + OWN_I16_OFF, nr, T16);
    cb_point(CB_OUT16, A + AT_Q_OFF, nr, T16);
    cb_wait_front(icb, nr * D_T);
    cb_wait_front(CB_IN16, nr);
    cb_wait_front(CB_W8, 32);
    const uint32_t bp = vs.get();
    cb_reserve_back(CB_OUT16, nr);

    tile_regs_acquire();
    reconfig_data_format_srca(CB_IN16);
    copy_init(CB_IN16);
    for (uint32_t r = 0; r < nr; ++r) copy_tile(CB_IN16, r, r);  // spt_pos_emb
    add_acc_init(CB_W16, CB_CONST);
    for (uint32_t r = 0; r < nr; ++r) add_acc(CB_W16, CB_CONST, bp, C_ZERO, r);  // + proj bias
    reconfig_data_format(CB_W8, icb);
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE, true>(icb, CB_W8, 0, 1, nr)));
    UNPACK((llk_unpack_AB_matmul_init(icb, CB_W8, 0, 1, nr, D_T)));
    UNPACK(({
        for (uint32_t k = 0; k < D_T; ++k) {
            llk_unpack_AB_matmul(icb, CB_W8, k, k, 1, nr, D_T);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE, true>(0, 1, nr, D_T)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT16);
    for (uint32_t r = 0; r < nr; ++r) pack_tile<true>(r, CB_OUT16, r);
    tile_regs_release();

    // Pop input CBs BEFORE pushing CB_OUT16 so BRISC can safely reuse CB_IN0 / CB_AUX16 immediately!
    cb_pop_front(CB_W8, 32);
    cb_pop_front(CB_IN16, nr);
    cb_pop_front(icb, nr * D_T);
    vs.step(2);
    cb_push_back(CB_OUT16, nr);
}

XVLA_OS void run_mlp_core(uint32_t role, uint32_t A) {
    const bool is_own = (role & R_OWN) != 0;
    const bool is_q0  = (role & R_Q0) != 0;
    const bool is_k   = (role & R_K) != 0;
    const bool is_v   = (role & R_V) != 0;

    // Point CB_IN0 to exact IN0_PAGES so BT=3 wraps cleanly to cbase(CB_IN0)!
    cb_point(CB_IN0, cbase(CB_IN0), IN0_PAGES, T8);

    // Prologue: Owners compute [img0 + bart_pos0, txt_plus_pos] -> CB_XRES -> Post-LN layernorm_embedding!
    if (is_own) {
        cb_point(CB_IN16, A + OWN_I16_OFF, VIEW_T + BT, T16);
        cb_wait_front(CB_IN16, VIEW_T + BT);
        cb_reserve_back(CB_XRES, BT);
        tile_regs_acquire();
        for (uint32_t r = 0; r < VIEW_T; ++r) {
            load(CB_IN16, r, r);
            load(CB_IN16, VIEW_T + r, 4 + r);
            fadd(r, 4 + r, r);
        }
        for (uint32_t r = 0; r < TXT_T; ++r) {
            load(CB_IN16, 2 * VIEW_T + r, VIEW_T + r);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES);
        for (uint32_t r = 0; r < BT; ++r) pack_tile<true>(r, CB_XRES, r);
        tile_regs_release();
        cb_push_back(CB_XRES, BT);
        cb_pop_front(CB_IN16, VIEW_T + BT);

        owner_postln(A);
    }

    for (uint32_t l = 0; l < N_L; ++l) {
        if (is_q0) {
            cb_point(CB_Q, A + AT_Q_OFF, BT * HD_T, T16);
            cb_point(CB_KV, A + AT_KV_OFF, 2 * BT * HD_T, T8);
            cb_wait_front(CB_IN0, IN0_PAGES);
            mm_k32_ct2(CB_Q, false, false);
            core_attn_single(A);
        } else if (is_k) {
            cb_point(CB_KV, A + AT_KV_OFF, BT * HD_T, T8);
            cb_wait_front(CB_IN0, IN0_PAGES);
            mm_k32_ct2(CB_KV, false, true);
        } else if (is_v) {
            cb_point(CB_KV, A + AT_KV_OFF, BT * HD_T, T8);
            cb_wait_front(CB_IN0, IN0_PAGES);
            mm_k32_ct2(CB_KV, false, false);
        }

        if (is_own) {
            owner_oproj_res();
            owner_postln(A);
        }

        core_mlp(A);

        if (is_own) {
            owner_fc2_reduce(A);
            owner_postln(A);
        }
    }

    // Epilogue on R_OWN: vlm_proj + aux_visual_proj -> DRAM x_ctx!
    if (is_own) {
        cb_wait_front(CB_XRES, BT);
        cb_pop_front(CB_XRES, BT);
        owner_proj_to_q(CB_IN0, BT, A);
        for (uint32_t c = 0; c < NAUX; ++c) {
            cb_point(CB_AUX16, cbase(CB_IN0), VIEW_T * D_T, T16);
            owner_proj_to_q(CB_AUX16, VIEW_T, A);
        }
    }
    vs.drain();
}

}  // namespace

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_MSK);

    if ((role & (R_MLP | R_OWN | R_PHUB | R_HSTAT)) == 0) return;

    const uint32_t A = cbase(CB_ARENA);
    cb_wait_front(CB_CONST, N_CONST);
    if (role & R_Q0) cb_wait_front(CB_MSK, BT);

    if (role & R_PHUB) {
        run_phub(A);
    } else if (role & R_HSTAT) {
        run_hstat();
    } else if (role & R_MLP) {
        run_mlp_core(role, A);
    }

    if (role & R_Q0) cb_pop_front(CB_MSK, BT);
    cb_pop_front(CB_CONST, N_CONST);
}
