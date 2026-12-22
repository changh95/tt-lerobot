// SPDX-License-Identifier: Apache-2.0
//
// LaWAM LAM_DECODER megakernel, TRISC: VLMToLAMQFormer (on R_QF) + 12L AdaLN LAMDecoderV2 + last_ln -> h_t1_pred.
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
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ld_defs.hpp"

#define NOINL __attribute__((noinline, noclone))

using namespace ldx;

namespace {

constexpr uint32_t C = get_compile_time_arg_val(CT_C);
constexpr MathFidelity FID = MathFidelity::HiFi4;

ALWI void mm_init_f(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
ALWI void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst)));
}
ALWI void mm_w(uint32_t in0, uint32_t t0, uint32_t t1, uint32_t dst) { mm_f(in0, CB_W, t0, t1, dst); }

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
    rsqrt_tile(a);
}
NOINL void fsqrt(uint32_t a) {
    sqrt_tile_init();
    sqrt_tile(a);
}
NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
NOINL void fsilu(uint32_t a) {
    silu_tile_init();
    silu_tile(a);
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
};
WS ws;

NOINL void skip_w(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        ws.next();
        ws.done();
    }
}

NOINL void mmw(uint32_t in0, uint32_t K, uint32_t nj) {
    mm_init_f(in0, CB_W);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_w(in0, k, w, j);
            ws.done();
        }
    }
}

NOINL void mmx(uint32_t in0, uint32_t t0, uint32_t nj) {
    mm_init_f(in0, CB_W);
    for (uint32_t j = 0; j < nj; ++j) {
        const uint32_t w = ws.next();
        mm_w(in0, t0, w, j);
        ws.done();
    }
}

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, f0, nf, y0, ny, bpad, nit, it[2], nl, eps_blk, eps_ln, vlm_m;
    bool band() const { return role & R_BAND; }
};
Me me;

// ================================================================ QFormer on R_QF core (0, 8)
constexpr uint32_t INV_2048_BITS = 0x3B000000u;  // 1/2048
constexpr uint32_t INV_32_BITS = 0x3D000000u;    // 1/32

// LayerNorm over 32 elements of fp32 CB_X[0], applying bf16 gamma/beta in CB_INX[g_idx / b_idx], result -> bf16 CB_AQ[0]
NOINL void qf_ln32_to_aq(uint32_t g_idx, uint32_t b_idx) {
    // Save q and q^2 in CB_SUM[0..1] (fp32 FPU operands)
    cb_wait_front(CB_X, NX_MAX);
    cb_reserve_back(CB_SUM, 2);
    tile_regs_acquire();
    load(CB_X, 0, 0);
    fmul(0, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_SUM, 0);
    pack_to(1, CB_SUM, 1);
    tile_regs_release();
    cb_push_back(CB_SUM, 2);

    cb_wait_front(CB_SUM, 2);
    cb_reserve_back(CB_AQ, 2 * HD_T);
    tile_regs_acquire();
    mm_init_f(CB_SUM, CB_CONST);
    mm_f(CB_SUM, CB_CONST, 0, C_ONES, 0);  // sum(x)
    mm_f(CB_SUM, CB_CONST, 1, C_ONES, 1);  // sum(x^2)
    fscale(0, INV_32_BITS);                // mu
    fscale(1, INV_32_BITS);                // E2
    fmul(0, 0, 2);
    fsub(1, 2, 2);
    faddc(2, me.eps_ln);
    frsqrt(2);                             // rstd
    load(CB_X, 0, 3);
    fsub(3, 0, 3);
    fmul(3, 2, 3);                         // (x - mu) * rstd
    load(CB_INX, g_idx, 4);
    load(CB_INX, b_idx, 5);
    fmul(3, 4, 3);
    fadd(3, 5, 3);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(3, CB_AQ, 0);
    tile_regs_release();
    cb_push_back(CB_AQ, 2 * HD_T);
    cb_pop_front(CB_SUM, 2);
}

NOINL void run_qformer() {
    const uint32_t vm = me.vlm_m;
    // 1) Read act_sel [vm tiles] into CB_C[0..vm-1]
    cb_reserve_back(CB_C, D_T);
    for (uint32_t r = 0; r < vm; ++r) {
        cb_wait_front(CB_QFW, 1);
        tile_regs_acquire();
        load(CB_QFW, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_C, r);
        tile_regs_release();
        cb_pop_front(CB_QFW, 1);
    }
    cb_push_back(CB_C, D_T);
    cb_wait_front(CB_C, D_T);

    // 2) h_act[:, j] = act_sel @ h_vlm[:, j] -> CB_INF[j], accumulate fp32 S & Q in CB_X[0..1]
    cb_reserve_back(CB_INF, INF_CAP);
    for (uint32_t j = 0; j < 64; ++j) {
        tile_regs_acquire();
        mm_init_f(CB_C, CB_QFW);
        for (uint32_t r = 0; r < vm; ++r) {
            cb_wait_front(CB_QFW, 1);
            mm_f(CB_C, CB_QFW, r, 0, 0);
            cb_pop_front(CB_QFW, 1);
        }
        fmul(0, 0, 3);  // x^2
        if (j > 0) {
            cb_wait_front(CB_X, NX_MAX);
            load(CB_X, 0, 1);
            load(CB_X, 1, 2);
            fadd(1, 0, 1);
            fadd(2, 3, 2);
            cb_pop_front(CB_X, NX_MAX);
        }
        tile_regs_commit();
        cb_reserve_back(CB_X, NX_MAX);
        tile_regs_wait();
        pack_to(0, CB_INF, j);
        pack_to(j == 0 ? 0 : 1, CB_X, 0);
        pack_to(j == 0 ? 3 : 2, CB_X, 1);
        tile_regs_release();
        cb_push_back(CB_X, NX_MAX);
    }
    cb_push_back(CB_INF, INF_CAP);
    cb_pop_front(CB_C, D_T);

    // Compute mu_kv, rstd_kv, std_kv, EXT_kv -> CB_MF[0]=rstd_kv, CB_AQ[0]=EXT_kv
    cb_wait_front(CB_X, NX_MAX);
    cb_reserve_back(CB_SUM, 2);
    tile_regs_acquire();
    load(CB_X, 0, 0);
    load(CB_X, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_SUM, 0);
    pack_to(1, CB_SUM, 1);
    tile_regs_release();
    cb_push_back(CB_SUM, 2);
    cb_pop_front(CB_X, NX_MAX);

    cb_wait_front(CB_SUM, 2);
    cb_reserve_back(CB_MU, N_MU);
    tile_regs_acquire();
    mm_init_f(CB_SUM, CB_CONST);
    mm_f(CB_SUM, CB_CONST, 0, C_ONES, 0);
    mm_f(CB_SUM, CB_CONST, 1, C_ONES, 1);
    fscale(0, INV_2048_BITS);
    fscale(1, INV_2048_BITS);
    fmul(0, 0, 2);
    fsub(1, 2, 2);
    faddc(2, me.eps_ln);
    fmul(0, 0, 3);
    fsub(1, 3, 3);
    faddc(3, me.eps_ln);
    frsqrt(2);
    fsqrt(3);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_MU);
    for (uint32_t i = 0; i < N_MU; ++i) {
        pack_tile<true>(i, CB_MU, i);
    }
    tile_regs_release();
    cb_push_back(CB_MU, N_MU);
    cb_pop_front(CB_SUM, 2);

    cb_wait_front(CB_MU, N_MU);
    cb_reserve_back(CB_AQ, 2 * HD_T);
    tile_regs_acquire();
    mm_init_f(CB_MU, CB_CONST);
    mm_f(CB_MU, CB_CONST, MU_MU, C_DM, 0);
    mm_f(CB_MU, CB_CONST, MU_SD, C_DS, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_AQ, 0);
    tile_regs_release();
    cb_push_back(CB_AQ, 2 * HD_T);

    // 3) K -> CB_KK[0], V -> CB_VV[0] (each: 64 tiles of W + 1 ext tile X)
    cb_wait_front(CB_INF, INF_CAP);
    cb_wait_front(CB_AQ, 2 * HD_T);
    for (uint32_t kv = 0; kv < 2; ++kv) {
        tile_regs_acquire();
        mm_init_f(CB_INF, CB_QFW);
        for (uint32_t j = 0; j < 64; ++j) {
            cb_wait_front(CB_QFW, 1);
            mm_f(CB_INF, CB_QFW, j, 0, 0);
            cb_pop_front(CB_QFW, 1);
        }
        cb_wait_front(CB_QFW, 1);
        mm_init_f(CB_AQ, CB_QFW);
        mm_f(CB_AQ, CB_QFW, 0, 0, 0);
        cb_pop_front(CB_QFW, 1);
        load(CB_MU32, MU_RS, 1);
        fmul(0, 1, 0);
        tile_regs_commit();
        const uint32_t dst_cb = kv == 0 ? CB_KK : CB_VV;
        cb_reserve_back(dst_cb, M * HD_T);
        tile_regs_wait();
        pack_to(0, dst_cb, 0);
        tile_regs_release();
        cb_push_back(dst_cb, M * HD_T);
    }
    cb_pop_front(CB_INF, INF_CAP);
    cb_pop_front(CB_AQ, 2 * HD_T);
    cb_pop_front(CB_MU, N_MU);

    // 4) Load Q_MASK[0..7] -> CB_INX[0..7], M_HEAD[0..7] -> CB_INX[8..15], W_out -> [16], q_plus_bout -> [17],
    //    gamma_ffn -> [18], beta_ffn -> [19], W_ff1[0..3] -> [20..23], b_ff1[0..3] -> [24..27],
    //    W_ff2[0..3] -> [28..31] (exact 32 tiles fit CB_INX!)
    cb_reserve_back(CB_INX, D_T);
    for (uint32_t t = 0; t < 32; ++t) {
        cb_wait_front(CB_QFW, 1);
        tile_regs_acquire();
        load(CB_QFW, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_INX, t);
        tile_regs_release();
        cb_pop_front(CB_QFW, 1);
    }
    cb_push_back(CB_INX, D_T);
    cb_wait_front(CB_INX, D_T);
    cb_wait_front(CB_KK, M * HD_T);
    cb_wait_front(CB_VV, M * HD_T);

    // 8-head dim-4 cross-attention accumulated in fp32 CB_X[0]
    for (uint32_t h = 0; h < 8; ++h) {
        tile_regs_acquire();
        mm_init_f(CB_INX, CB_KK, 1);
        mm_f(CB_INX, CB_KK, h, 0, 0);
        mm_init_f(CB_CONST, CB_CONST);
        mm_f(CB_CONST, CB_CONST, C_IDENT, C_MASK_QF, 0);
        tile_regs_commit();
        cb_reserve_back(CB_A32, 2 * M);
        cb_reserve_back(CB_S16, M);
        tile_regs_wait();
        pack_to(0, CB_A32, 0);
        pack_to(0, CB_S16, 0);
        tile_regs_release();
        cb_push_back(CB_A32, 2 * M);
        cb_push_back(CB_S16, M);

        cb_wait_front(CB_S16, M);
        cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        reconfig_data_format(CB_S16, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, 0, C_ONES, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_M, 0);
        tile_regs_release();
        reduce_uninit(CB_S16);
        cb_push_back(CB_M, 1);
        cb_pop_front(CB_S16, M);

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

        cb_wait_front(CB_A32, 2 * M);
        cb_wait_front(CB_MF, 1);
        cb_reserve_back(CB_AP, 2 * M);
        tile_regs_acquire();
        load(CB_A32, 0, 0);
        load(CB_MF, 0, 1);
        fsub(0, 1, 0);
        exp_tile_init<false>();
        exp_tile<false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_AP, A32_P);
        tile_regs_release();
        cb_push_back(CB_AP, 2 * M);
        cb_pop_front(CB_A32, 2 * M);
        cb_pop_front(CB_MF, 1);

        cb_wait_front(CB_AP, 2 * M);
        cb_reserve_back(CB_AQ, 2 * HD_T);
        tile_regs_acquire();
        mm_init_f(CB_AP, CB_CONST);
        mm_f(CB_AP, CB_CONST, A32_P, C_ONES, 0);
        mm_init_f(CB_AP, CB_VV);
        mm_f(CB_AP, CB_VV, A32_P, 0, 1);
        frecip(0);
        fmul(1, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(1, CB_AQ, 0);
        tile_regs_release();
        cb_push_back(CB_AQ, 2 * HD_T);
        cb_pop_front(CB_AP, 2 * M);

        // Mask head h columns into running attn_out in CB_X[0]
        cb_wait_front(CB_AQ, 2 * HD_T);
        tile_regs_acquire();
        mm_init_f(CB_AQ, CB_INX);
        mm_f(CB_AQ, CB_INX, 0, 8 + h, 0);
        if (h > 0) {
            cb_wait_front(CB_X, NX_MAX);
            load(CB_X, 0, 1);
            fadd(0, 1, 0);
            cb_pop_front(CB_X, NX_MAX);
        }
        tile_regs_commit();
        cb_reserve_back(CB_X, NX_MAX);
        tile_regs_wait();
        pack_to(0, CB_X, 0);
        tile_regs_release();
        cb_push_back(CB_X, NX_MAX);
        cb_pop_front(CB_AQ, 2 * HD_T);
    }
    cb_pop_front(CB_KK, M * HD_T);
    cb_pop_front(CB_VV, M * HD_T);

    // 5) q1 = attn_out @ W_out + (query + b_out) -> fp32 CB_X[0]
    cb_wait_front(CB_X, NX_MAX);
    cb_reserve_back(CB_AQ, 2 * HD_T);
    tile_regs_acquire();
    load(CB_X, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_AQ, 0);
    tile_regs_release();
    cb_push_back(CB_AQ, 2 * HD_T);
    cb_pop_front(CB_X, NX_MAX);

    cb_wait_front(CB_AQ, 2 * HD_T);
    cb_reserve_back(CB_X, NX_MAX);
    tile_regs_acquire();
    mm_init_f(CB_AQ, CB_INX);
    mm_f(CB_AQ, CB_INX, 0, 16, 0);          // attn_out @ W_out
    mm_init_f(CB_CONST, CB_INX);
    mm_f(CB_CONST, CB_INX, C_IDENT, 17, 0); // + (query + b_out)
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_X, 0);
    tile_regs_release();
    cb_push_back(CB_X, NX_MAX);
    cb_pop_front(CB_AQ, 2 * HD_T);

    // 6) fn = LN_ffn(q1) -> CB_AQ[0], ff1 = GELU(fn @ W_ff1 + b_ff1) -> CB_S16[0..3]
    qf_ln32_to_aq(18, 19);
    cb_wait_front(CB_AQ, 2 * HD_T);
    cb_reserve_back(CB_S16, M);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        mm_init_f(CB_AQ, CB_INX);
        mm_f(CB_AQ, CB_INX, 0, 20 + k, k);
        mm_init_f(CB_CONST, CB_INX);
        mm_f(CB_CONST, CB_INX, C_IDENT, 24 + k, k);
    }
    gelu_tile_init<false>();
    for (uint32_t k = 0; k < 4; ++k) {
        gelu_tile<false>(k);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_S16);
    for (uint32_t k = 0; k < 4; ++k) {
        pack_tile<true>(k, CB_S16, k);
    }
    tile_regs_release();
    cb_push_back(CB_S16, M);
    cb_pop_front(CB_AQ, 2 * HD_T);

    // q2 = q1 + ff1 @ W_ff2 + b_ff2 -> fp32 CB_X[0]
    cb_wait_front(CB_S16, M);
    cb_wait_front(CB_QFW, 1);  // b_ff2
    tile_regs_acquire();
    mm_init_f(CB_S16, CB_INX);
    for (uint32_t k = 0; k < 4; ++k) {
        mm_f(CB_S16, CB_INX, k, 28 + k, 0);
    }
    mm_init_f(CB_CONST, CB_QFW);
    mm_f(CB_CONST, CB_QFW, C_IDENT, 0, 0);
    cb_wait_front(CB_X, NX_MAX);
    load(CB_X, 0, 1);
    fadd(0, 1, 0);
    tile_regs_commit();
    cb_pop_front(CB_X, NX_MAX);
    cb_reserve_back(CB_X, NX_MAX);
    tile_regs_wait();
    pack_to(0, CB_X, 0);
    tile_regs_release();
    cb_push_back(CB_X, NX_MAX);
    cb_pop_front(CB_S16, M);
    cb_pop_front(CB_QFW, 1);
    cb_pop_front(CB_INX, D_T);

    // 7) Load gamma_fin, beta_fin -> CB_INX[0..1], final_norm(q2) -> pred_latent in CB_AQ[0]
    cb_reserve_back(CB_INX, D_T);
    for (uint32_t t = 0; t < 2; ++t) {
        cb_wait_front(CB_QFW, 1);
        tile_regs_acquire();
        load(CB_QFW, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_INX, t);
        tile_regs_release();
        cb_pop_front(CB_QFW, 1);
    }
    cb_push_back(CB_INX, D_T);
    cb_wait_front(CB_INX, D_T);
    qf_ln32_to_aq(0, 1);
    cb_pop_front(CB_INX, D_T);
    cb_pop_front(CB_X, NX_MAX);

    // 8) c = SiLU(pred_latent @ W_act_in + b_act_in), broadcast row 0 to all 32 rows -> 8 x 4 tiles via CB_OUT
    // Stream order in C_QFW: interleaved (W_act_in[j], b_act_in[j]) for j = 0..31!
    cb_wait_front(CB_AQ, 2 * HD_T);
    for (uint32_t b0 = 0; b0 < D_T; b0 += 4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            cb_wait_front(CB_QFW, 1);
            mm_init_f(CB_AQ, CB_QFW);
            mm_f(CB_AQ, CB_QFW, 0, 0, k);
            cb_pop_front(CB_QFW, 1);
            cb_wait_front(CB_QFW, 1);
            mm_init_f(CB_CONST, CB_QFW);
            mm_f(CB_CONST, CB_QFW, C_IDENT, 0, k);
            cb_pop_front(CB_QFW, 1);
        }
        for (uint32_t k = 0; k < 4; ++k) {
            fsilu(k);
        }
        tile_regs_commit();
        cb_reserve_back(CB_S16, M);
        tile_regs_wait();
        pack_reconfig_data_format(CB_S16);
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile<true>(k, CB_S16, k);
        }
        tile_regs_release();
        cb_push_back(CB_S16, M);

        // Broadcast row 0 to all 32 rows via C_E0 @ CB_S16[k]
        cb_wait_front(CB_S16, M);
        cb_reserve_back(CB_OUT, OUT_CAP);
        tile_regs_acquire();
        mm_init_f(CB_CONST, CB_S16);
        for (uint32_t k = 0; k < 4; ++k) {
            mm_f(CB_CONST, CB_S16, C_E0, k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile<true>(k, CB_OUT, k);
        }
        tile_regs_release();
        cb_push_back(CB_OUT, OUT_CAP);
        cb_pop_front(CB_S16, M);
    }
    cb_pop_front(CB_AQ, 2 * HD_T);
}

// ================================================================ LayerNorm statistics (1024 or 768)
NOINL void stats_in(bool is_768) {
    cb_wait_front(CB_STAT, C_MAX);
    cb_reserve_back(CB_TOT, 1);
    tile_regs_acquire();
    mm_init_f(CB_STAT, CB_CONST);
    for (uint32_t c = 0; c < C; ++c) {
        mm_f(CB_STAT, CB_CONST, c, C_IDENT, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_TOT, 0);
    tile_regs_release();
    cb_push_back(CB_TOT, 1);
    cb_pop_front(CB_STAT, C_MAX);

    const uint32_t cb0 = is_768 ? C_B0_768 : C_B0_1024;
    const uint32_t cb1 = is_768 ? C_B1_768 : C_B1_1024;
    const uint32_t eps = is_768 ? me.eps_ln : me.eps_blk;

    cb_wait_front(CB_TOT, 1);
    cb_reserve_back(CB_MU, N_MU);
    tile_regs_acquire();
    mm_init_f(CB_TOT, CB_CONST);
    mm_f(CB_TOT, CB_CONST, 0, cb0, 0);
    mm_f(CB_TOT, CB_CONST, 0, cb1, 1);
    fmul(0, 0, 2);
    fsub(1, 2, 2);
    faddc(2, eps);
    frsqrt(2);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_MU);
    pack_tile<true>(0, CB_MU, MU_MU);
    pack_tile<true>(2, CB_MU, MU_RS);
    tile_regs_release();
    cb_push_back(CB_MU, N_MU);
    cb_pop_front(CB_TOT, 1);
    cb_wait_front(CB_MU, N_MU);
}

// Save DST[0..n-1] to fp32 CB_X and push row sum/sumsq partial -> CB_STO (no CB_OUT push!)
NOINL void save_residual_stats(uint32_t n, bool pop_old) {
    tile_regs_commit();
    if (pop_old) {
        cb_pop_front(CB_X, NX_MAX);
    }
    cb_reserve_back(CB_X, NX_MAX);
    tile_regs_wait();
    pack_reconfig_data_format(CB_X);
    for (uint32_t j = 0; j < n; ++j) {
        pack_tile<true>(j, CB_X, j);
    }
    tile_regs_release();
    cb_push_back(CB_X, NX_MAX);

    cb_wait_front(CB_X, NX_MAX);
    cb_reserve_back(CB_SUM, 2);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_X);
    copy_init(CB_X);
    for (uint32_t j = 0; j < n; ++j) {
        copy_tile(CB_X, j, j);
    }
    fadd(0, 1, 3);
    fmul(0, 0, 4);
    fmul(1, 1, 7);
    fadd(4, 7, 4);
    if (n > 2) {
        fadd(3, 2, 3);
        fmul(2, 2, 7);
        fadd(4, 7, 4);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SUM);
    pack_tile<true>(3, CB_SUM, 0);
    pack_tile<true>(4, CB_SUM, 1);
    tile_regs_release();
    cb_push_back(CB_SUM, 2);

    cb_wait_front(CB_SUM, 2);
    cb_reserve_back(CB_STO, 1);
    tile_regs_acquire();
    mm_init_f(CB_SUM, CB_CONST);
    mm_f(CB_SUM, CB_CONST, 0, C_L0, 0);
    mm_f(CB_SUM, CB_CONST, 1, C_L1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_pop_front(CB_SUM, 2);
}

// Compute modulated x = bf16((x - mu) * rstd * scale1 + shift) -> CB_OUT (nx tiles)
NOINL void emit_modulated(uint32_t sh_slot, uint32_t sc_slot) {
    cb_wait_front(CB_X, NX_MAX);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_acquire();
    load(CB_MU32, MU_MU, 4);
    load(CB_MU32, MU_RS, 5);
    reconfig_data_format_srca(CB_X);
    copy_init(CB_X);
    for (uint32_t j = 0; j < me.nx; ++j) {
        copy_tile(CB_X, j, j);
    }
    for (uint32_t j = 0; j < me.nx; ++j) {
        fsub(j, 4, j);
        fmul(j, 5, j);
        load(CB_MOD, sc_slot + j, 6);
        load(CB_MOD, sh_slot + j, 7);
        fmul(j, 6, j);
        fadd(j, 7, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t j = 0; j < me.nx; ++j) {
        pack_tile<true>(j, CB_OUT, j);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_MU, N_MU);
}

// Compute 6 modulation vectors (sh_a, sc_a, gt_a, sh_m, sc_m, gt_m) for this column's nx tiles -> CB_MOD[0..17]
NOINL void compute_mod() {
    cb_reserve_back(CB_MOD, 6 * NX_MAX);
    for (uint32_t p = 0; p < 6; ++p) {
        tile_regs_acquire();
        mmw(CB_C, D_T, me.nx);
        mmx(CB_CONST, C_E0, me.nx);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_MOD);
        for (uint32_t j = 0; j < me.nx; ++j) {
            pack_tile<true>(j, CB_MOD, p * NX_MAX + j);
        }
        tile_regs_release();
    }
    cb_push_back(CB_MOD, 6 * NX_MAX);
    cb_wait_front(CB_MOD, 6 * NX_MAX);
}

NOINL void proj_in(uint32_t ipad) {
    cb_wait_front(CB_HT, INF_CAP);
    cb_wait_front(CB_PB, 2 * M);
    tile_regs_acquire();
    mmw(CB_HT, IN_T, me.nx);
    mmx(CB_CONST, C_E0, me.nx);
    for (uint32_t j = 0; j < me.nx; ++j) {
        load(CB_PB, j, 7);
        fadd(j, 7, j);
    }
    cb_pop_front(CB_HT, INF_CAP);
    cb_pop_front(CB_PB, 2 * M);
    save_residual_stats(me.nx, false);
    skip_w(ipad);
}

NOINL void qkv() {
    cb_wait_front(CB_INX, D_T);
    for (uint32_t j = 0; j < me.nh; ++j) {
        tile_regs_acquire();
        mmw(CB_INX, D_T, HD_T);
        mmx(CB_CONST, C_E0, HD_T);
        tile_regs_commit();
        cb_reserve_back(CB_OUT, OUT_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        pack_tile<true>(0, CB_OUT, 0);
        pack_tile<true>(1, CB_OUT, 1);
        tile_regs_release();
        cb_push_back(CB_OUT, OUT_CAP);
    }
    cb_pop_front(CB_INX, D_T);
}

// Bidirectional attention over M = 8 key tiles (no mask, no RoPE, 2-pass exact fp32 residual max)
constexpr uint32_t ATT_CHUNK = 4;

NOINL void att_scores(uint32_t j0, uint32_t n) {
    mm_init_f(CB_AQ, CB_KK, 1);
    for (uint32_t jj = 0; jj < n; ++jj) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f(CB_AQ, CB_KK, d, (j0 + jj) * HD_T + d, jj);
        }
    }
}

NOINL void att_item() {
    cb_wait_front(CB_AQ, HD_T);
    cb_wait_front(CB_KK, M * HD_T);
    cb_reserve_back(CB_S16, M);
    tile_regs_acquire();
    att_scores(0, M);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_S16);
    for (uint32_t j = 0; j < M; ++j) {
        pack_tile<true>(j, CB_S16, j);
    }
    tile_regs_release();
    cb_push_back(CB_S16, M);

    cb_wait_front(CB_S16, M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_S16, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
    for (uint32_t j = 0; j < M; ++j) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, j, C_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_S16);
    cb_push_back(CB_M, 1);
    cb_pop_front(CB_S16, M);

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

    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_AP, 2 * M);
    for (uint32_t j0 = 0; j0 < M; j0 += ATT_CHUNK) {
        tile_regs_acquire();
        att_scores(j0, ATT_CHUNK);
        load(CB_MF, 0, 7);
        sub_binary_tile_init();
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
            sub_binary_tile(jj, 7, jj);
        }
        exp_tile_init<false>();
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
            exp_tile<false>(jj);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_AP);
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
            pack_tile<true>(jj, CB_AP, A32_P + j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_AP, 2 * M);
    cb_pop_front(CB_MF, 1);

    cb_wait_front(CB_AP, 2 * M);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_acquire();
    mm_init_f(CB_AP, CB_CONST);
    for (uint32_t j = 0; j < M; ++j) {
        mm_f(CB_AP, CB_CONST, A32_P + j, C_ONES, 0);
    }
    cb_wait_front(CB_VV, M * HD_T);
    mm_init_f(CB_AP, CB_VV);
    for (uint32_t j = 0; j < M; ++j) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f(CB_AP, CB_VV, A32_P + j, j * HD_T + d, 1 + d);
        }
    }
    frecip(0);
    fmul(1, 0, 1);
    fmul(2, 0, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    pack_tile<true>(1, CB_OUT, 0);
    pack_tile<true>(2, CB_OUT, 1);
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_AP, 2 * M);
    cb_pop_front(CB_AQ, HD_T);
    cb_pop_front(CB_KK, M * HD_T);
    cb_pop_front(CB_VV, M * HD_T);
}

NOINL void att() {
    for (uint32_t k = 0; k < me.nit; ++k) {
        att_item();
    }
}

NOINL void proj() {
    cb_wait_front(CB_INA, INF_CAP);
    tile_regs_acquire();
    mmw(CB_INA, D_T, me.nx);
    mmx(CB_CONST, C_E0, me.nx);
    cb_wait_front(CB_X, NX_MAX);
    for (uint32_t j = 0; j < me.nx; ++j) {
        load(CB_MOD, 2 * NX_MAX + j, 6);  // gate_msa
        load(CB_X, j, 7);
        fmul(j, 6, j);
        fadd(j, 7, j);
    }
    cb_pop_front(CB_INA, INF_CAP);
    save_residual_stats(me.nx, true);
    stats_in(false);
    emit_modulated(3 * NX_MAX, 4 * NX_MAX);  // shift_mlp, scale1_mlp
}

NOINL void fc1() {
    cb_wait_front(CB_INX, D_T);
    for (uint32_t fb = 0; fb < me.nf; fb += FB) {
        const uint32_t nb = me.nf - fb < FB ? me.nf - fb : FB;
        tile_regs_acquire();
        mmw(CB_INX, D_T, nb);
        mmx(CB_CONST, C_E0, nb);
        gelu_tile_init<false>();
        for (uint32_t t = 0; t < nb; ++t) {
            gelu_tile<false>(t);
        }
        tile_regs_commit();
        cb_reserve_back(CB_FO, FO_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_FO);
        for (uint32_t t = 0; t < nb; ++t) {
            pack_tile<true>(t, CB_FO, t);
        }
        tile_regs_release();
        cb_push_back(CB_FO, FO_CAP);
    }
    for (uint32_t fb = (me.nf + FB - 1) / FB; fb < FB_BLKS; ++fb) {
        cb_reserve_back(CB_FO, FO_CAP);
        cb_push_back(CB_FO, FO_CAP);
    }
    cb_pop_front(CB_INX, D_T);
}

NOINL void fc2(bool last_layer, uint32_t opad) {
    cb_wait_front(CB_INF, INF_CAP);
    tile_regs_acquire();
    mmw(CB_INF, F_T, me.nx);
    mmx(CB_CONST, C_E0, me.nx);
    cb_wait_front(CB_X, NX_MAX);
    for (uint32_t j = 0; j < me.nx; ++j) {
        load(CB_MOD, 5 * NX_MAX + j, 6);  // gate_mlp
        load(CB_X, j, 7);
        fmul(j, 6, j);
        fadd(j, 7, j);
    }
    cb_pop_front(CB_INF, INF_CAP);
    cb_pop_front(CB_MOD, 6 * NX_MAX);
    if (!last_layer) {
        save_residual_stats(me.nx, true);
        skip_w(me.bpad);
        return;
    }
    // Emit final bf16(x) -> CB_OUT for row gather into CB_INX
    tile_regs_commit();
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t j = 0; j < me.nx; ++j) {
        pack_tile<true>(j, CB_OUT, j);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_X, NX_MAX);
    skip_w(me.bpad);

    // project_output(1024 -> 768) + last_ln(768) -> h_t1_pred!
    cb_wait_front(CB_INX, D_T);
    tile_regs_acquire();
    mmw(CB_INX, D_T, me.ny);
    mmx(CB_CONST, C_E0, me.ny);
    cb_pop_front(CB_INX, D_T);
    save_residual_stats(me.ny, false);
    skip_w(opad);

    stats_in(true);  // 1/768, eps_ln = 1e-5
    cb_wait_front(CB_PB, 2 * M);
    cb_wait_front(CB_X, NX_MAX);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_acquire();
    load(CB_MU32, MU_MU, 4);
    load(CB_MU32, MU_RS, 5);
    reconfig_data_format_srca(CB_X);
    copy_init(CB_X);
    for (uint32_t j = 0; j < me.ny; ++j) {
        copy_tile(CB_X, j, j);
    }
    for (uint32_t j = 0; j < me.ny; ++j) {
        fsub(j, 4, j);
        fmul(j, 5, j);
        load(CB_PB, j, 6);
        load(CB_PB, NY_MAX + j, 7);
        fmul(j, 6, j);
        fadd(j, 7, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t j = 0; j < me.ny; ++j) {
        pack_tile<true>(j, CB_OUT, j);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_PB, 2 * M);
    cb_pop_front(CB_MU, N_MU);
    cb_pop_front(CB_X, NX_MAX);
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
    me.y0 = get_arg_val<uint32_t>(A_Y0);
    me.ny = get_arg_val<uint32_t>(A_NY);
    me.bpad = get_arg_val<uint32_t>(A_BPAD);
    me.nit = get_arg_val<uint32_t>(A_NIT);
    me.it[0] = get_arg_val<uint32_t>(A_IT0);
    me.it[1] = get_arg_val<uint32_t>(A_IT1);
    me.nl = get_common_arg_val<uint32_t>(C_NL);
    me.eps_blk = get_common_arg_val<uint32_t>(C_EPS_BLK);
    me.eps_ln = get_common_arg_val<uint32_t>(C_EPS_LN);
    me.vlm_m = get_common_arg_val<uint32_t>(C_VLM_M);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_INX, CB_W, CB_OUT);
    cb_wait_front(CB_CONST, N_CONST);
    if (me.role & R_QF) {
        run_qformer();
    }
    const uint32_t ipad = get_arg_val<uint32_t>(A_NPI) * PAGE_TILES - me.nx * (IN_T + 1);
    const uint32_t opad = get_arg_val<uint32_t>(A_NPO) * PAGE_TILES - me.ny * (D_T + 1);
    if (me.band()) {
        proj_in(ipad);
        cb_wait_front(CB_C, D_T);
    }
    for (uint32_t l = 0; l < me.nl; ++l) {
        if (me.band()) {
            compute_mod();
            stats_in(false);
            emit_modulated(0, NX_MAX);  // shift_msa, scale1_msa
            qkv();
        }
        att();
        if (me.band()) {
            proj();
            fc1();
            fc2(l + 1 == me.nl, opad);
        }
    }
    if (me.band()) {
        cb_pop_front(CB_C, D_T);
    }
}
