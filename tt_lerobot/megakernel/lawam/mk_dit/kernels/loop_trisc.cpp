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

#define NOINL __attribute__((noinline, noclone))

using namespace dlx;

namespace {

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
NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
NOINL void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
NOINL void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
NOINL void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile(a); }
NOINL void frecip(uint32_t a) { recip_tile_init(); recip_tile(a); }
NOINL void fsilu(uint32_t a) { silu_tile_init(); silu_tile(a); }
NOINL void frelu(uint32_t a) { relu_tile_init(); relu_tile(a); }
NOINL void fgelu_tanh(uint32_t a) { gelu_tanh_tile_init(); gelu_tanh_tile(a); }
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
};
WS ws;

NOINL void skip_w(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        ws.next();
        ws.done();
    }
}

// DST[dst0..dst0+nj-1] += sum_k in0[k] @ W_k,j + (add_bias ? C_E0 @ b_j : 0)
NOINL void mm_col(uint32_t in0, uint32_t K, uint32_t nj, bool add_bias) {
    mm_init_f(in0, CB_W);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_f(in0, CB_W, k, w, j);
            ws.done();
        }
    }
    if (add_bias) {
        mm_init_f(CB_CONST, CB_W);
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_f(CB_CONST, CB_W, C_E0, w, j);
            ws.done();
        }
    }
}

struct Me {
    uint32_t idx, role, dit_pad, eenc_pad, edec_pad;
    uint32_t nsteps, dt, vlm_m, eps_blk, eps_out;
    bool own() const { return role & R_OWN; }
    bool att() const { return role & R_ATT; }
    bool hub() const { return role & R_HUB; }
};
Me me;

// Save owner's DST[0] to fp32 CB_XR and emit packed partial stats (S0 | Q0) -> CB_STO
NOINL void owner_save_stats(bool pop_old) {
    tile_regs_commit();
    if (pop_old) {
        cb_pop_front(CB_XR, 1);
    }
    cb_reserve_back(CB_XR, 1);
    tile_regs_wait();
    pack_to(0, CB_XR, 0);
    tile_regs_release();
    cb_push_back(CB_XR, 1);

    cb_wait_front(CB_XR, 1);
    cb_reserve_back(CB_SUM, 2);
    tile_regs_acquire();
    load(CB_XR, 0, 0);
    fmul(0, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_SUM, 0);
    pack_to(1, CB_SUM, 1);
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

// H_S (hub c=31): sum 32 CB_ST tiles -> [mu, rstd] -> CB_OUT32[0..1]
NOINL void hs_compute_mr(uint32_t eps) {
    cb_wait_front(CB_ST, ST_CAP);
    cb_reserve_back(CB_TOT, 1);
    tile_regs_acquire();
    mm_init_f(CB_ST, CB_CONST);
    for (uint32_t i = 0; i < DT; ++i) {
        mm_f(CB_ST, CB_CONST, i, C_IDENT, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_TOT, 0);
    tile_regs_release();
    cb_push_back(CB_TOT, 1);
    cb_pop_front(CB_ST, ST_CAP);

    cb_wait_front(CB_TOT, 1);
    cb_reserve_back(CB_OUT32, 2);
    tile_regs_acquire();
    mm_init_f(CB_TOT, CB_CONST);
    mm_f(CB_TOT, CB_CONST, 0, C_B0, 0);
    mm_f(CB_TOT, CB_CONST, 0, C_B1, 1);
    fmul(0, 0, 2);
    fsub(1, 2, 2);
    faddc(2, eps);
    frsqrt(2);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_OUT32, 0);
    pack_to(2, CB_OUT32, 1);
    tile_regs_release();
    cb_push_back(CB_OUT32, 2);
    cb_pop_front(CB_TOT, 1);
}

// Owner emits x_hat -> CB_OUT16[0]
// mode: 0 = affine-free LN ((x - mu) * rstd), 1 = AdaLN + action_time_emb, 2 = AdaLN only (output head)
NOINL void owner_emit_xhat(uint32_t mode) {
    cb_wait_front(CB_MR, 2);
    cb_wait_front(CB_XR, 1);
    if (mode >= 1) {
        cb_wait_front(CB_MOD, 2);
    }
    cb_reserve_back(CB_OUT16, 4);
    tile_regs_acquire();
    load(CB_XR, 0, 0);
    load(CB_MR, 0, 1);  // mu
    load(CB_MR, 1, 2);  // rstd
    fsub(0, 1, 0);
    fmul(0, 2, 0);
    if (mode >= 1) {
        load(CB_MOD, 0, 3);  // 1 + scale
        load(CB_MOD, 1, 4);  // shift
        fmul(0, 3, 0);
        fadd(0, 4, 0);
        if (mode == 1) {
            load(CB_POS, 0, 5);  // action_time_emb
            fadd(0, 5, 0);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_OUT16, 0);
    tile_regs_release();
    cb_push_back(CB_OUT16, 4);
    cb_pop_front(CB_MR, 2);
    if (mode >= 1) {
        cb_pop_front(CB_MOD, 2);
    }
}

// Attention on core h = me.idx (0..15)
// kind: 0 = VLM cross (bi = l/4, KT = vlm_m, mask CB_VMASK), 1 = IMG cross (bi = l/4, KT = 16, no mask), 2 = self (KT = 1, C_MASK_SELF)
constexpr uint32_t ATT_CHUNK = 4;

NOINL void att_scores(uint32_t kind, uint32_t kv_cb, uint32_t k_off, uint32_t j0, uint32_t n) {
    mm_init_f(CB_QL, kv_cb, 1);
    for (uint32_t jj = 0; jj < n; ++jj) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f(CB_QL, kv_cb, d, k_off + (j0 + jj) * HD_T + d, jj);
        }
    }
    if (kind == 0) {
        mm_init_f(CB_CONST, CB_VMASK);
        for (uint32_t jj = 0; jj < n; ++jj) {
            mm_f(CB_CONST, CB_VMASK, C_IDENT, j0 + jj, jj);
        }
    } else if (kind == 2) {
        mm_init_f(CB_CONST, CB_CONST);
        mm_f(CB_CONST, CB_CONST, C_IDENT, C_MASK_SELF, 0);
    }
}

NOINL void run_att(uint32_t l) {
    cb_wait_front(CB_QL, 6);
    const uint32_t kind = (l & 1) ? 2u : ((l & 2) ? 1u : 0u);
    const uint32_t bi = l >> 2;
    const uint32_t KT = (kind == 0) ? me.vlm_m : ((kind == 1) ? IMG_M : 1u);
    const uint32_t kv_cb = (kind == 0) ? CB_KV_VLM : ((kind == 1) ? CB_KV_IMG : CB_QL);
    const uint32_t k_off = (kind == 0) ? (bi * 2 * VLM_M_MAX * HD_T) : ((kind == 1) ? (bi * 2 * IMG_M * HD_T) : 2u);
    const uint32_t v_off = (kind == 0) ? (k_off + me.vlm_m * HD_T) : ((kind == 1) ? (k_off + IMG_M * HD_T) : 4u);

    // Pass 1: scores -> bf16 CB_S16[0..KT-1]
    cb_reserve_back(CB_S16, IMG_M);
    for (uint32_t j0 = 0; j0 < KT; j0 += ATT_CHUNK) {
        const uint32_t n = (KT - j0) < ATT_CHUNK ? (KT - j0) : ATT_CHUNK;
        tile_regs_acquire();
        att_scores(kind, kv_cb, k_off, j0, n);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_S16);
        for (uint32_t jj = 0; jj < n; ++jj) {
            pack_tile<true>(jj, CB_S16, j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_S16, IMG_M);

    // Row max -> CB_M -> broadcast CB_MF
    cb_wait_front(CB_S16, IMG_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_S16, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
    for (uint32_t j = 0; j < KT; ++j) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, j, C_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_S16);
    cb_push_back(CB_M, 1);
    cb_pop_front(CB_S16, IMG_M);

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

    // Pass 2: P = exp(S - m) -> fp32 CB_AP[0..KT-1]
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_AP, IMG_M);
    for (uint32_t j0 = 0; j0 < KT; j0 += ATT_CHUNK) {
        const uint32_t n = (KT - j0) < ATT_CHUNK ? (KT - j0) : ATT_CHUNK;
        tile_regs_acquire();
        att_scores(kind, kv_cb, k_off, j0, n);
        load(CB_MF, 0, 7);
        sub_binary_tile_init();
        for (uint32_t jj = 0; jj < n; ++jj) {
            sub_binary_tile(jj, 7, jj);
        }
        exp_tile_init<false>();
        for (uint32_t jj = 0; jj < n; ++jj) {
            exp_tile<false>(jj);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_AP);
        for (uint32_t jj = 0; jj < n; ++jj) {
            pack_tile<true>(jj, CB_AP, j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_AP, IMG_M);
    cb_pop_front(CB_MF, 1);

    // O = (P @ V) / (P @ ONES) -> bf16 CB_OUT16[0..1]
    cb_wait_front(CB_AP, IMG_M);
    cb_reserve_back(CB_OUT16, 4);
    tile_regs_acquire();
    mm_init_f(CB_AP, CB_CONST);
    for (uint32_t j = 0; j < KT; ++j) {
        mm_f(CB_AP, CB_CONST, j, C_ONES, 0);
    }
    mm_init_f(CB_AP, kv_cb);
    for (uint32_t j = 0; j < KT; ++j) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f(CB_AP, kv_cb, j, v_off + j * HD_T + d, 1 + d);
        }
    }
    frecip(0);
    fmul(1, 0, 1);
    fmul(2, 0, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT16);
    pack_tile<true>(1, CB_OUT16, 0);
    pack_tile<true>(2, CB_OUT16, 1);
    tile_regs_release();
    cb_push_back(CB_OUT16, 4);
    cb_pop_front(CB_AP, IMG_M);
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
    if (me.att()) {
        cb_wait_front(CB_VMASK, VLM_M_MAX);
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
            cb_wait_front(CB_XN, DT);
            cb_reserve_back(CB_OUT16, 4);
            tile_regs_acquire();
            mm_col(CB_XN, 1, 1, true);
            fsilu(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_OUT16, 0);
            tile_regs_release();
            cb_push_back(CB_OUT16, 4);
            cb_pop_front(CB_XN, DT);

            cb_wait_front(CB_O, DT);
            tile_regs_acquire();
            mm_col(CB_O, DT, 1, true);
            cb_pop_front(CB_O, DT);
            owner_save_stats(false);
            skip_w(me.eenc_pad);
        }
        if (me.hub()) {
            hs_compute_mr(me.eps_blk);
        }

        // 2) 16 AlternateVLDiT blocks
        for (uint32_t l = 0; l < NBLK; ++l) {
            if (me.own()) {
                owner_emit_xhat(1);  // AdaLN + action_time_emb
            }
            cb_wait_front(CB_XN, DT);
            const bool cross = (l & 1) == 0;
            if (cross) {
                if (me.own()) {
                    tile_regs_acquire();
                    mm_col(CB_XN, DT, 1, true);  // q_c (pre-scaled 1/8)
                    tile_regs_commit();
                    cb_reserve_back(CB_OUT16, 4);
                    tile_regs_wait();
                    pack_to(0, CB_OUT16, 0);
                    tile_regs_release();
                    cb_push_back(CB_OUT16, 4);
                }
            } else {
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
                    tile_regs_commit();
                    cb_reserve_back(CB_OUT16, 4);
                    tile_regs_wait();
                    pack_to(0, CB_OUT16, 0);
                    tile_regs_release();
                    cb_push_back(CB_OUT16, 4);
                }
            }
            cb_pop_front(CB_XN, DT);

            if (me.att()) {
                run_att(l);
            }

            // O-proj + residual + LN3 stats
            if (me.own()) {
                cb_wait_front(CB_O, DT);
                tile_regs_acquire();
                mm_col(CB_O, DT, 1, true);
                cb_wait_front(CB_XR, 1);
                load(CB_XR, 0, 1);
                fadd(0, 1, 0);
                cb_pop_front(CB_O, DT);
                owner_save_stats(true);
            }
            if (me.hub()) {
                hs_compute_mr(me.eps_blk);
            }
            if (me.own()) {
                owner_emit_xhat(0);  // affine-free LN3
            }

            // FF0: 2 f-tiles per core + GELU-tanh
            cb_wait_front(CB_XN, DT);
            tile_regs_acquire();
            mm_col(CB_XN, DT, 2, true);
            fgelu_tanh(0);
            fgelu_tanh(1);
            tile_regs_commit();
            cb_reserve_back(CB_OUT16, 4);
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT16);
            pack_tile<true>(0, CB_OUT16, 0);
            pack_tile<true>(1, CB_OUT16, 1);
            tile_regs_release();
            cb_push_back(CB_OUT16, 4);
            cb_pop_front(CB_XN, DT);

            // FF2: 2 K-groups of 64 tiles each
            cb_wait_front(CB_FL, KG_T);
            if (!me.own()) {
                // Group 1 partial -> fp32 CB_OUT32[0] -> owner
                tile_regs_acquire();
                mm_col(CB_FL, KG_T, 1, false);
                tile_regs_commit();
                cb_reserve_back(CB_OUT32, 2);
                tile_regs_wait();
                pack_to(0, CB_OUT32, 0);
                tile_regs_release();
                cb_push_back(CB_OUT32, 2);
                cb_pop_front(CB_FL, KG_T);
            } else {
                // Group 0 partial + bias + Group 1 partial + residual
                tile_regs_acquire();
                mm_col(CB_FL, KG_T, 1, true);
                cb_pop_front(CB_FL, KG_T);
                cb_wait_front(CB_PT, 1);
                load(CB_PT, 0, 1);
                fadd(0, 1, 0);
                cb_pop_front(CB_PT, 1);
                cb_wait_front(CB_XR, 1);
                load(CB_XR, 0, 2);
                fadd(0, 2, 0);
                owner_save_stats(true);
            }
            if (me.hub()) {
                hs_compute_mr((l + 1 == NBLK) ? me.eps_out : me.eps_blk);
            }
        }
        skip_w(me.dit_pad);

        // 3) Output head: AdaLN_out -> folded (proj_out_2 @ dec1 + ReLU) -> dec2 -> Euler update!
        if (me.own()) {
            owner_emit_xhat(2);  // AdaLN_out (no pos emb)
        }
        cb_wait_front(CB_XN, DT);
        if (me.own()) {
            tile_regs_acquire();
            mm_col(CB_XN, DT, 1, true);  // folded proj_out_2 @ dec1
            frelu(0);
            tile_regs_commit();
            cb_reserve_back(CB_OUT16, 4);
            tile_regs_wait();
            pack_to(0, CB_OUT16, 0);
            tile_regs_release();
            cb_push_back(CB_OUT16, 4);
            cb_pop_front(CB_XR, 1);
        }
        cb_pop_front(CB_XN, DT);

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
                cb_reserve_back(CB_OUT32, 2);
            }
            tile_regs_wait();
            pack_to(1, CB_A, 0);
            if (step + 1 == me.nsteps) {
                pack_to(1, CB_OUT32, 0);
            }
            tile_regs_release();
            cb_push_back(CB_A, 1);
            if (step + 1 == me.nsteps) {
                cb_push_back(CB_OUT32, 2);
            }
        }
        if (me.own()) {
            skip_w(me.edec_pad);
        }
    }
    if (me.hub()) cb_pop_front(CB_A, 1);
    if (me.own()) cb_pop_front(CB_POS, 1);
    if (me.att()) {
        cb_pop_front(CB_VMASK, VLM_M_MAX);
        cb_pop_front(CB_KV_VLM, KV_VLM_CAP);
        cb_pop_front(CB_KV_IMG, KV_IMG_CAP);
    }
}
