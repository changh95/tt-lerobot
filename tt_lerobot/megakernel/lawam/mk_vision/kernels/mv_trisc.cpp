// SPDX-License-Identifier: Apache-2.0
//
// VLA-JEPA VISION megakernel, TRISC: all arithmetic of one vision tower (LLK usage adapted from the PREFIX
// megakernel, ../../mk_prefix/kernels/mp_trisc.cpp).
//
// Band core (x, y) holds row tiles r = 0, 1 (global 2y + r). Per block l (the BRISC lands the inputs / ships the
// outputs in the same order; the column's weight stream, arena.py, holds the weight tiles in this consumption order):
//   STATS : T = sum of the row's partial-statistics tiles (FPU, identity), mu_r / E2_r = T @ B (column select x 1/1024),
//           rstd_r = rsqrt(E2 - mu^2 + eps), std_r = sqrt(..), EXT_r = mu_r @ DM + std_r @ DS = [-mu | std] (bf16)
//   QKV   : per head unit: acc = x @ W' + EXT @ [c ; bias'] (K 32 + 1), * rstd; q / k: RoPE (fp32 tables) -> bf16
//   ATT   : items (camera, head, q row tile): S = q K^T (8 key tiles of the camera), fp32 softmax, O = P V / l
//   PROJ  : x += attn @ Wp + E0 @ [b] (fp32 residual); ship bf16(x) + the packed partial statistics
//   FC1   : blocks of FB f tiles: GELU-tanh(rstd (x @ W1' + EXT @ [c ; bias'])) -> bf16 (row gather)
//   FC2   : x += f @ W2 + E0 @ [b]; ship as PROJ
//   MERGER (after blocks 5 / 11 / 17 / 23): every band normalises its x slice ((x - mu') rstd', per patch row or per
//           merged token), selects the 2x2-merged rows (exact 0/1 matmuls) and ships them (DRAM staging); bands
//           0..3 then run fc1 (K 128 + bias) + GELU(erf) and fc2 (K 128 + bias) for merged row tile y.
// Matmuls: bf16 weights, HiFi4 (MV_FID overrides), fp32 DST accumulation; residual, statistics, softmax in fp32.
// DST: fp32_dest_acc_en + dst_full_sync_en = 8 fp32 tiles. A released DST reads as 0 for FPU accumulation; every SFPU
// operand is written in the current section first (EXPERT megakernel finding).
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
#include "mv_defs.hpp"
#if defined(MV_FC1P) && (defined(TRISC_MATH) || defined(TRISC_PACK))
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "mv_sfpu.hpp"
#endif

#define NOINL __attribute__((noinline, noclone))

#ifdef MV_PROF
uint32_t tslot = 0xFF;
ALWI volatile uint32_t* tprof_ptr() {
    const auto& iface = get_local_cb_interface(mvx::CB_SYNC);
    return reinterpret_cast<volatile uint32_t*>(((iface.fifo_limit - iface.fifo_size) << 4) + mvx::SYNC_PROF);
}
#define TPEV(e) UNPACK((tslot != 0xFF ? (void)(tprof_ptr()[192 + tslot * 16 + (e)] = get_timestamp_32b()) : (void)0))
#define TPEVP(e) PACK((tslot != 0xFF ? (void)(tprof_ptr()[192 + tslot * 16 + (e)] = get_timestamp_32b()) : (void)0))
uint32_t titem = 0;
#define TAEV(e) PACK(((tslot == 0 && titem < 3) ? (void)(tprof_ptr()[226 + titem * 6 + (e)] = get_timestamp_32b()) : (void)0))
// merger 1 (after block 11): 244 + e, e = 0 produce start (U), 1 produce end (P), 2 fc1 start (U), 3 fc1 end (P),
// 4 fc2 start (U), 5 fc2 end (P)
bool tmrg = false;
#define TMEVU(e) UNPACK((tmrg ? (void)(tprof_ptr()[244 + (e)] = get_timestamp_32b()) : (void)0))
#define TMEVP(e) PACK((tmrg ? (void)(tprof_ptr()[244 + (e)] = get_timestamp_32b()) : (void)0))
#else
#define TMEVU(e)
#define TMEVP(e)
#define TAEV(e)
#define TPEV(e)
#define TPEVP(e)
#endif

using namespace mvx;

namespace {

constexpr uint32_t C = get_compile_time_arg_val(CT_C);

#ifdef MV_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(MV_FID);
#else
constexpr MathFidelity FID = MathFidelity::HiFi4;
#endif

// ---------------------------------------------------------------- LLK wrappers
ALWI void mm_init_f(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    reconfig_data_format(in1, in0);  // matmul: SrcA <- in1, SrcB <- in0
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
ALWI void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst)));
}
ALWI void mm_w(uint32_t in0, uint32_t t0, uint32_t t1, uint32_t dst) {
#ifndef MV_NOMATH
    mm_f(in0, CB_W, t0, t1, dst);
#endif
}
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
NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// weight stream: tiles are consumed in pages of PAGE_TILES (segments are padded to whole pages)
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

constexpr uint32_t NONE = 0xFFFF;
// row tile 1 of the band (2-camera map) or none (MV_CAM1: one row tile per band)
constexpr uint32_t R1(uint32_t v) { return RBK > 1 ? v : NONE; }
// DST[j] += sum_k in0[a0 + k s] @ W_k,j and (a1 != NONE) DST[d1 + j] += sum_k in0[a1 + k s] @ W_k,j, for j < nj
// (weights k-major, nj per k; each weight tile serves both row tiles)
NOINL void mmw(uint32_t in0, uint32_t K, uint32_t nj, uint32_t a0, uint32_t s, uint32_t a1, uint32_t d1) {
    mm_init_f(in0, CB_W);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_w(in0, a0 + k * s, w, j);
            if (a1 != NONE) {
                mm_w(in0, a1 + k * s, w, d1 + j);
            }
            ws.done();
        }
    }
}
// the extra K tile: DST[j] += in0[t0] @ X_j and (t1 != NONE) DST[d1 + j] += in0[t1] @ X_j
NOINL void mmx(uint32_t in0, uint32_t t0, uint32_t t1, uint32_t nj, uint32_t d1) {
    mm_init_f(in0, CB_W);
    for (uint32_t j = 0; j < nj; ++j) {
        const uint32_t w = ws.next();
        mm_w(in0, t0, w, j);
        if (t1 != NONE) {
            mm_w(in0, t1, w, d1 + j);
        }
        ws.done();
    }
}

struct Me {
    uint32_t idx, role, x, y, h0, nh, n0, nx, f0, nf, m0, nm, bpad, mpad, nit, it[3], nl, dump, eps;
    bool band() const { return role & R_BAND; }
};
Me me;

// ================================================================ statistics (consumer side of a LayerNorm)
// kind: 0 = block LN only, 1 = + deepstack merger parameters (merged-token statistics: G4 means of the 4 rows)
NOINL void stats_in(uint32_t kind) {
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
    // mu_r, E2_r (0..3); rstd_r (4, 5); std_r (6, 7)
    cb_wait_front(CB_TOT, 1);
    cb_reserve_back(CB_MU, 8);
    tile_regs_acquire();
    mm_init_f(CB_TOT, CB_CONST);
    for (uint32_t q = 0; q < 2 * RBK; ++q) {
        mm_f(CB_TOT, CB_CONST, 0, C_B0 + q, q);
    }
    for (uint32_t r = 0; r < RBK; ++r) {
        fmul(2 * r, 2 * r, 4 + r);
        fsub(2 * r + 1, 4 + r, 4 + r);
        faddc(4 + r, me.eps);
        fmul(2 * r, 2 * r, 6 + r);
        fsub(2 * r + 1, 6 + r, 6 + r);
        faddc(6 + r, me.eps);
    }
    frsqrt(4);
    if (RBK > 1) {
        frsqrt(5);
    }
    fsqrt(6);
    if (RBK > 1) {
        fsqrt(7);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_MU);
    for (uint32_t i = 0; i < 8; ++i) {
        pack_tile<true>(i, CB_MU, i);
    }
    tile_regs_release();
    cb_push_back(CB_MU, 8);
    cb_pop_front(CB_TOT, 1);
    // EXT_r = mu_r @ DM + std_r @ DS = [-mu | std | 0 ...] (bf16)
    cb_wait_front(CB_MU, 8);
    cb_reserve_back(CB_EXT, RBK);
    tile_regs_acquire();
    mm_init_f(CB_MU, CB_CONST);
    for (uint32_t r = 0; r < RBK; ++r) {
        mm_f(CB_MU, CB_CONST, MU_MU + 2 * r, C_DM, r);
        mm_f(CB_MU, CB_CONST, MU_SD + r, C_DS, r);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_EXT);
    for (uint32_t r = 0; r < RBK; ++r) {
        pack_tile<true>(r, CB_EXT, r);
    }
    tile_regs_release();
    cb_push_back(CB_EXT, RBK);
    // merger parameters (tiles 8..11): deepstack = merged-token mean / rstd; otherwise left unused
    cb_reserve_back(CB_MU, 4);
    if (kind == 1) {
        tile_regs_acquire();
        mm_init_f(CB_CONST, CB_MU);
        for (uint32_t q = 0; q < 2 * RBK; ++q) {
            mm_f(CB_CONST, CB_MU, C_G4, q, q);  // G4 @ mu_r / G4 @ E2_r
        }
        for (uint32_t r = 0; r < RBK; ++r) {
            fmul(2 * r, 2 * r, 4 + r);
            fsub(2 * r + 1, 4 + r, 4 + r);
            faddc(4 + r, me.eps);
        }
        frsqrt(4);
        if (RBK > 1) {
            frsqrt(5);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_MU);
        pack_tile<true>(0, CB_MU, 0);  // mu'_0  (abs 8)
        pack_tile<true>(4, CB_MU, 1);  // rstd'_0 (abs 9)
        pack_tile<true>(2, CB_MU, 2);  // mu'_1  (abs 10)
        pack_tile<true>(5, CB_MU, 3);  // rstd'_1 (abs 11)
        tile_regs_release();
    }
    cb_push_back(CB_MU, 4);
    cb_wait_front(CB_MU, N_MU);
    cb_wait_front(CB_EXT, RBK);
}

NOINL void stats_pop() {
    cb_pop_front(CB_MU, N_MU);
    cb_pop_front(CB_EXT, RBK);
}

// ================================================================ residual
// DST[r * 3 + j] = new x: store it (fp32, CB_X) and ship bf16(x) (CB_OUT, k-major j * 2 + r: the slice of the row's
// CB_INX); then the packed partial statistics S0 | Q0 | S1 | Q1 (row sums of x / x^2 over the slice) -> CB_STO.
NOINL void residual_out(bool pop_old) {
    const uint32_t nx = me.nx;
    tile_regs_commit();
    if (pop_old) {
        cb_pop_front(CB_X, RBK * NX_MAX);
    }
    cb_reserve_back(CB_X, RBK * NX_MAX);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_X);
    for (uint32_t r = 0; r < RBK; ++r) {
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(r * 3 + j, CB_X, r * 3 + j);
        }
    }
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t r = 0; r < RBK; ++r) {
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(r * 3 + j, CB_OUT, j * RBK + r);
        }
    }
    tile_regs_release();
    cb_push_back(CB_X, RBK * NX_MAX);
    cb_push_back(CB_OUT, OUT_CAP);
    // sums: S_r (3 / 5), Q_r (4 / 6); x tiles 0..2, square temp 7
    cb_wait_front(CB_X, RBK * NX_MAX);
    cb_reserve_back(CB_SUM, 4);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RBK; ++r) {
        const uint32_t s = 3 + 2 * r, q = 4 + 2 * r;
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_X, r * 3 + j, j);
        }
        fadd(0, 1, s);
        fmul(0, 0, q);
        fmul(1, 1, 7);
        fadd(q, 7, q);
        if (nx > 2) {
            fadd(s, 2, s);
            fmul(2, 2, 7);
            fadd(q, 7, q);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SUM);
    for (uint32_t i = 0; i < 2 * RBK; ++i) {
        pack_tile<true>(3 + i, CB_SUM, i);
    }
    tile_regs_release();
    cb_push_back(CB_SUM, 4);
    cb_wait_front(CB_SUM, 4);
    cb_reserve_back(CB_STO, 1);
    tile_regs_acquire();
    mm_init_f(CB_SUM, CB_CONST);
    for (uint32_t q = 0; q < 2 * RBK; ++q) {
        mm_f(CB_SUM, CB_CONST, q, C_L0 + q, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_pop_front(CB_SUM, 4);
}

// DST[r * 3 + j] += x[r][j] (the residual)
NOINL void add_residual() {
    cb_wait_front(CB_X, RBK * NX_MAX);
    for (uint32_t r = 0; r < RBK; ++r) {
        for (uint32_t j = 0; j < me.nx; ++j) {
            load(CB_X, r * 3 + j, 7);
            fadd(r * 3 + j, 7, r * 3 + j);
        }
    }
}


// x0 = pix @ Wp + (pos + b)
NOINL void patch_embed(uint32_t ppad) {
    cb_wait_front(CB_PIX, INF_CAP);
    cb_wait_front(CB_PB, 2 * CAM_T);
    tile_regs_acquire();
    mmw(CB_PIX, PE_T, me.nx, 0, RBK, R1(1), 3);
    for (uint32_t r = 0; r < RBK; ++r) {
        for (uint32_t j = 0; j < me.nx; ++j) {
            load(CB_PB, r * 3 + j, 7);
            fadd(r * 3 + j, 7, r * 3 + j);
        }
    }
    cb_pop_front(CB_PIX, INF_CAP);
    cb_pop_front(CB_PB, 2 * CAM_T);
    residual_out(false);
    skip_w(ppad);
}

// ================================================================ QKV
NOINL void qkv_unit(uint32_t u) {
    tile_regs_acquire();
    mmw(CB_INX, D_T, HD_T, 0, RBK, R1(1), 2);
    mmx(CB_EXT, 0, R1(1), HD_T, 2);
    for (uint32_t r = 0; r < RBK; ++r) {  // * rstd_r
        load(CB_MU32, MU_RS + r, 4);
        mul_binary_tile_init();
        mul_binary_tile(2 * r, 4, 2 * r);
        mul_binary_tile(2 * r + 1, 4, 2 * r + 1);
    }
    if (u < 2 * NHEAD) {  // q / k: RoPE on (c0, c1): out0 = n0 cos0 + n1 sinS0, out1 = n1 cos1 + n0 sinS1
        for (uint32_t r = 0; r < RBK; ++r) {
            const uint32_t a = 2 * r, b = 2 * r + 1, t = r * 4;
            reconfig_data_format_srca(CB_TAB);
            copy_init(CB_TAB);
            copy_tile(CB_TAB, t + 2, 4);
            copy_tile(CB_TAB, t + 3, 5);
            copy_tile(CB_TAB, t + 0, 6);
            copy_tile(CB_TAB, t + 1, 7);
            mul_binary_tile_init();
            mul_binary_tile(b, 4, 4);  // n1 sinS0
            mul_binary_tile(a, 5, 5);  // n0 sinS1
            mul_binary_tile(a, 6, a);  // n0 cos0
            mul_binary_tile(b, 7, b);  // n1 cos1
            add_binary_tile_init();
            add_binary_tile(a, 4, a);
            add_binary_tile(b, 5, b);
        }
    }
    tile_regs_commit();
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t i = 0; i < 2 * RBK; ++i) {
        pack_tile<true>(i, CB_OUT, i);  // r * 2 + c: row tile r's page = tiles 2r, 2r + 1
    }
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
}

NOINL void qkv() {
    cb_wait_front(CB_INX, RBK * D_T);
    TPEV(0);
    for (uint32_t j = 0; j < me.nh; ++j) {
        qkv_unit(me.h0 + j);
    }
    cb_pop_front(CB_INX, RBK * D_T);
    stats_pop();
    TPEVP(1);
}

// ================================================================ attention item (camera, head, q row tile)
constexpr uint32_t ATT_CHUNK = 4;
NOINL void att_scores(uint32_t j0, uint32_t n) {  // DST jj = q . K_{j0 + jj}^T (fp32 accumulation)
    mm_init_f(CB_AQ, CB_KK, 1);
    for (uint32_t jj = 0; jj < n; ++jj) {
        for (uint32_t d = 0; d < HD_T; ++d) {
            mm_f(CB_AQ, CB_KK, d, (j0 + jj) * HD_T + d, jj);
        }
    }
}

// scores once in bf16 for the row max only; the fp32 scores are recomputed per exp chunk (16 cheap matmuls instead of
// packing and reloading 8 fp32 tiles)
NOINL void att_item() {
    cb_wait_front(CB_AQ, HD_T);
    cb_wait_front(CB_KK, CAM_T * HD_T);
    TAEV(0);
    cb_reserve_back(CB_S16, CAM_T);
    tile_regs_acquire();
    att_scores(0, CAM_T);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_S16);
    for (uint32_t j = 0; j < CAM_T; ++j) {
        pack_tile<true>(j, CB_S16, j);
    }
    tile_regs_release();
    cb_push_back(CB_S16, CAM_T);
    TAEV(1);
    // row max (column vector) -> broadcast over the columns
    cb_wait_front(CB_S16, CAM_T);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_S16, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, CB_M);
    for (uint32_t j = 0; j < CAM_T; ++j) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_S16, CB_CONST, j, C_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_S16);
    cb_push_back(CB_M, 1);
    cb_pop_front(CB_S16, CAM_T);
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
    TAEV(2);
    // P = exp(S - m) (fp32) -> AP tiles 8..15
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_AP, 2 * CAM_T);
    for (uint32_t j0 = 0; j0 < CAM_T; j0 += ATT_CHUNK) {
        tile_regs_acquire();
        att_scores(j0, ATT_CHUNK);
        load(CB_MF, 0, 7);
        sub_binary_tile_init();
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
            sub_binary_tile(jj, 7, jj);
        }
#if defined(MV_EXP21)  // precision preset: the 15-instruction exp_21f (bf16-accurate, max rel. error 1.7e-3) on the
                       // fp32 DST (the SFPU load / store follow the DST format; only the result is rounded to bf16)
        exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
            exp_tile<false, false, InputClamping::ClampToNegative, 8, false>(jj);
        }
#elif defined(MV_EXP_APPROX)
        exp_tile_init<true>();
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
            exp_tile<true>(jj);
        }
#else
        exp_tile_init<false>();
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
            exp_tile<false>(jj);
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_AP);
        for (uint32_t jj = 0; jj < ATT_CHUNK; ++jj) {
            pack_tile<true>(jj, CB_AP, A32_P + j0 + jj);
        }
        tile_regs_release();
    }
    cb_push_back(CB_AP, 2 * CAM_T);
    TAEV(3);
    cb_pop_front(CB_MF, 1);
    // l = P @ ONES (row sums in every column), O = (P @ V) / l
    cb_wait_front(CB_AP, 2 * CAM_T);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_acquire();
    mm_init_f(CB_AP, CB_CONST);
    for (uint32_t j = 0; j < CAM_T; ++j) {
        mm_f(CB_AP, CB_CONST, A32_P + j, C_ONES, 0);
    }
    cb_wait_front(CB_VV, CAM_T * HD_T);
    mm_init_f(CB_AP, CB_VV);
    for (uint32_t j = 0; j < CAM_T; ++j) {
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
    cb_pop_front(CB_AP, 2 * CAM_T);
    cb_pop_front(CB_AQ, HD_T);
    cb_pop_front(CB_KK, CAM_T * HD_T);
    cb_pop_front(CB_VV, CAM_T * HD_T);
    TAEV(4);
#ifdef MV_PROF
    ++titem;
#endif
}

NOINL void att() {
    for (uint32_t k = 0; k < me.nit; ++k) {
        att_item();
    }
    TPEVP(2);
}

// ================================================================ PROJ, FC1, FC2
NOINL void proj() {
    cb_wait_front(CB_INA, INF_CAP);
    TPEV(3);
    tile_regs_acquire();
    mmw(CB_INA, D_T, me.nx, 0, 1, R1(D_T), 3);
    mmx(CB_CONST, C_E0, R1(C_E0), me.nx, 3);
    TPEV(4);
    add_residual();
    cb_pop_front(CB_INA, INF_CAP);
    residual_out(true);
    TPEVP(5);
}

#ifndef MV_FC1P
NOINL void fc1() {
    cb_wait_front(CB_INX, RBK * D_T);
    TPEV(6);
    for (uint32_t fb = 0; fb < me.nf; fb += FB) {
        const uint32_t nb = me.nf - fb < FB ? me.nf - fb : FB;
        tile_regs_acquire();
        mmw(CB_INX, D_T, nb, 0, RBK, R1(1), 3);
        mmx(CB_EXT, 0, R1(1), nb, 3);
        load(CB_MU32, MU_RS, 6);
        if (RBK > 1) {
            load(CB_MU32, MU_RS + 1, 7);
        }
        mul_binary_tile_init();
        for (uint32_t t = 0; t < nb; ++t) {
            mul_binary_tile(t, 6, t);
            if (RBK > 1) {
                mul_binary_tile(3 + t, 7, 3 + t);
            }
        }
        gelu_tanh_tile_init();
        for (uint32_t t = 0; t < nb; ++t) {
            gelu_tanh_tile(t);
            if (RBK > 1) {
                gelu_tanh_tile(3 + t);
            }
        }
        tile_regs_commit();
        cb_reserve_back(CB_FO, FO_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_FO);
        for (uint32_t t = 0; t < nb; ++t) {
            pack_tile<true>(t, CB_FO, t * RBK);
            if (RBK > 1) {
                pack_tile<true>(3 + t, CB_FO, t * 2 + 1);
            }
        }
        tile_regs_release();
        cb_push_back(CB_FO, FO_CAP);
    }
    for (uint32_t fb = (me.nf + FB - 1) / FB; fb < FB_BLKS; ++fb) {  // pad pushes: FB_BLKS per op
        cb_reserve_back(CB_FO, FO_CAP);
        cb_push_back(CB_FO, FO_CAP);
    }
    cb_pop_front(CB_INX, RBK * D_T);
    stats_pop();
    TPEVP(7);
}
#endif

#ifdef MV_FC1P
// ---------------------------------------------------------------- pipelined epilogue (MV_FC1P, MK_LOG 3.10)
// Every other routine runs with the full-sync DST (8 fp32 tiles). For one phase both threads switch the DST to
// half-sync (h_begin / h_end: the LLK sync inits, MATH first waits until every earlier section is released): two
// halves of 4 fp32 tiles, so the math thread's matmuls into one half overlap the pack thread's SFPU epilogue + pack
// of the other (the stock pack-thread SFPU scheme of the SDPA kernels). Half layout: 0, 1 = the section's two
// accumulators, 2, 3 = operand tiles loaded once per half (first two sections). A section is released without the
// half-wide ZEROACC: the pack thread clears only the accumulators (ZEROACC CLR_16 of their 8 16-row blocks, the
// eltwise dest-reuse addressing), so the operand tiles survive (the SFPU reads the physical rows). h_end returns to
// full-sync and closes with one empty standard section, whose release clears the whole DST.
// Device facts (bring-up 2026-11-18, MK_LOG 3.10): an FPU accumulation onto rows the SFPU wrote (even zeros) is
// wrong, so the accumulators are cleared with ZEROACC; and overlapping math and pack-thread SFPU inside the
// full-sync DST (same fp32 bank) corrupted the results, while one section at a time was exact.
NOINL void h_begin() {
    MATH((_llk_math_pack_sync_init_<DstSync::SyncHalf, DST_ACCUM_MODE>()));
    PACK((_llk_pack_dest_init_<DstSync::SyncHalf, DST_ACCUM_MODE>()));
}
NOINL void h_end() {
    MATH((_llk_math_pack_sync_init_<DstSync::SyncFull, DST_ACCUM_MODE>()));
    PACK((_llk_pack_dest_init_<DstSync::SyncFull, DST_ACCUM_MODE>()));
    tile_regs_acquire();  // the empty closing section: its standard release clears the whole DST
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
}
ALWI void h_acquire() { MATH((_llk_math_wait_for_dest_available_<DstSync::SyncHalf>())); }
ALWI void h_commit() { MATH((_llk_math_dest_section_done_<DstSync::SyncHalf, DST_ACCUM_MODE>())); }
// PACK: wait for the next committed half (the gate blocks the SFPU too)
ALWI void h_wait() {
    PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_SFPU,
                     ckernel::semaphore::t6_sem(ckernel::semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
}
// PACK: the half's accumulators (local 0, 1) were packed: clear their 8 16-row blocks, release the half
NOINL void h_release() {
    PACK(({
        TTI_STALLWAIT(p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::PACK | p_stall::WAIT_SFPU);
        ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
        for (uint32_t i = 0; i < 8; ++i) {
            TT_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, i);
        }
        TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::MATH);
        _llk_pack_dest_section_done_<DstSync::SyncHalf, DST_ACCUM_MODE, false>();
    }));
}

// fc1 with the rstd * GELU-tanh epilogue on the pack thread: section t = f tile t of both row tiles (local 0, 1),
// rstd_0 / rstd_1 at local 2, 3. Weight stream: one f tile at a time (k-major + its extra K tile),
// arena.block_stream(..., fc1p=True). CB_FO pushes and the BRISC's f gather are unchanged (blocks of FB).
NOINL void fc1() {
    cb_wait_front(CB_INX, RBK * D_T);
    TPEV(6);
    h_begin();
    gelu_tanh_tile_init_pack();
    pack_reconfig_data_format(CB_FO);
    for (uint32_t t = 0; t < me.nf; ++t) {
        const uint32_t slot = t % FB;
        h_acquire();
        if (t < 2) {  // the operand tiles of this half
            load(CB_MU32, MU_RS, 2);
            if (RBK > 1) {
                load(CB_MU32, MU_RS + 1, 3);
            }
            mm_init_f(CB_INX, CB_W);
        }
        for (uint32_t k = 0; k < D_T; ++k) {
            const uint32_t w = ws.next();
            mm_w(CB_INX, RBK * k, w, 0);
            if (RBK > 1) {
                mm_w(CB_INX, RBK * k + 1, w, 1);
            }
            ws.done();
        }
        {  // the extra K tile [-mu | std] @ [c ; bias'] (CB_EXT: same tile format as CB_INX, no re-init)
            const uint32_t w = ws.next();
            mm_w(CB_EXT, 0, w, 0);
            if (RBK > 1) {
                mm_w(CB_EXT, 1, w, 1);
            }
            ws.done();
        }
        h_commit();
        if (slot == 0) {
            cb_reserve_back(CB_FO, FO_CAP);
        }
        h_wait();
        PACK(SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mv_rgelu, 0, 2, 0, VectorMode::RC));
        if (RBK > 1) {
            PACK(SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mv_rgelu, 1, 3, 1, VectorMode::RC));
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        pack_tile<true>(0, CB_FO, slot * RBK);
        if (RBK > 1) {
            pack_tile<true>(1, CB_FO, slot * 2 + 1);
        }
        h_release();
        if (slot + 1 == FB || t + 1 == me.nf) {
            cb_push_back(CB_FO, FO_CAP);
        }
    }
    h_end();
    for (uint32_t fb = (me.nf + FB - 1) / FB; fb < FB_BLKS; ++fb) {  // pad pushes: FB_BLKS per op
        cb_reserve_back(CB_FO, FO_CAP);
        cb_push_back(CB_FO, FO_CAP);
    }
    cb_pop_front(CB_INX, RBK * D_T);
    stats_pop();
    TPEVP(7);
}
#endif

NOINL void fc2(bool dump_now) {
    cb_wait_front(CB_INF, INF_CAP);
    TPEV(8);
    tile_regs_acquire();
    mmw(CB_INF, F_T, me.nx, 0, RBK, R1(1), 3);
    mmx(CB_CONST, C_E0, R1(C_E0), me.nx, 3);
    TPEV(9);
    add_residual();
    cb_pop_front(CB_INF, INF_CAP);
    if (dump_now) {  // debug: x (fp32) -> CB_O32 instead of the next LN
        tile_regs_commit();
        cb_reserve_back(CB_O32, RBK * NX_MAX);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t r = 0; r < RBK; ++r) {
            for (uint32_t j = 0; j < me.nx; ++j) {
                pack_tile<true>(r * 3 + j, CB_O32, r * 3 + j);
            }
        }
        tile_regs_release();
        cb_push_back(CB_O32, RBK * NX_MAX);
    } else {
        residual_out(true);
    }
    skip_w(me.bpad);
    TPEVP(10);
}

// ================================================================ mergers
// producer (every band): n = bf16((x - mu') rstd') -> CB_N; then the 2x2-merged rows of merged row tile y / 2:
// Y_p = sum_i SEL[p][y % 2][i] @ n[i] (rows 16 h .. 16 h + 15 valid) -> CB_OUT, two pushes of 2 p x nx tiles
NOINL void mrg_produce(bool deep) {
    // selection tile of merged patch p from row tile i: 2-camera map SEL[p][h][i] (h = y % 2: rows 16 h ..), MV_CAM1
    // SEL1[p][q] (q = y % 4: rows 8 q ..)
#ifdef MV_CAM1
    const uint32_t nx = me.nx, h = me.y & 3;
#define MV_SEL(p, i) (C_SEL + (p) * 4 + h)
#else
    const uint32_t nx = me.nx, h = me.y & 1;
#define MV_SEL(p, i) (C_SEL + ((p) * 2 + h) * 2 + (i))
#endif
    cb_wait_front(CB_X, RBK * NX_MAX);
    TMEVU(0);
    cb_reserve_back(CB_N, RBK * NX_MAX);
    tile_regs_acquire();
    for (uint32_t r = 0; r < RBK; ++r) {
        load(CB_MU32, deep ? MU_NM + 2 * r : MU_MU + 2 * r, 6);
        load(CB_MU32, deep ? MU_NM + 2 * r + 1 : MU_RS + r, 7);
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        for (uint32_t j = 0; j < nx; ++j) {
            copy_tile(CB_X, r * 3 + j, r * 3 + j);
        }
        sub_binary_tile_init();
        for (uint32_t j = 0; j < nx; ++j) {
            sub_binary_tile(r * 3 + j, 6, r * 3 + j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < nx; ++j) {
            mul_binary_tile(r * 3 + j, 7, r * 3 + j);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_N);
    for (uint32_t r = 0; r < RBK; ++r) {
        for (uint32_t j = 0; j < nx; ++j) {
            pack_tile<true>(r * 3 + j, CB_N, r * 3 + j);
        }
    }
    tile_regs_release();
    cb_push_back(CB_N, RBK * NX_MAX);
    cb_wait_front(CB_N, RBK * NX_MAX);
    for (uint32_t s = 0; s < 2; ++s) {
        tile_regs_acquire();
        mm_init_f(CB_CONST, CB_N);
        for (uint32_t pp = 0; pp < 2; ++pp) {
            const uint32_t p = 2 * s + pp;
            for (uint32_t j = 0; j < nx; ++j) {
                for (uint32_t i = 0; i < RBK; ++i) {
                    mm_f(CB_CONST, CB_N, MV_SEL(p, i), i * 3 + j, pp * 3 + j);
                }
            }
        }
        tile_regs_commit();
        cb_reserve_back(CB_OUT, OUT_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t pp = 0; pp < 2; ++pp) {
            for (uint32_t j = 0; j < nx; ++j) {
                pack_tile<true>(pp * 3 + j, CB_OUT, pp * 3 + j);
            }
        }
        tile_regs_release();
        cb_push_back(CB_OUT, OUT_CAP);
    }
    cb_pop_front(CB_N, RBK * NX_MAX);
    TMEVP(1);
#undef MV_SEL
}

// merger band: fc1 (K 128 + bias) + GELU(erf) in blocks of MFB, fc2 (K 128 + bias) -> CB_OUT (nm tiles)
NOINL void mrg_compute() {
    cb_wait_front(CB_INF, INF_CAP);  // merged input at 0..127
    TMEVU(2);
    for (uint32_t fb = 0; fb < me.nf; fb += MFB) {
        const uint32_t nb = me.nf - fb < MFB ? me.nf - fb : MFB;
        tile_regs_acquire();
        mmw(CB_INF, MK_T, nb, 0, 1, NONE, 0);
        mmx(CB_CONST, C_E0, NONE, nb, 0);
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
    for (uint32_t fb = (me.nf + MFB - 1) / MFB; fb < MFB_BLKS; ++fb) {
        cb_reserve_back(CB_FO, FO_CAP);
        cb_push_back(CB_FO, FO_CAP);
    }
    cb_pop_front(CB_INF, INF_CAP);
    TMEVP(3);
    cb_wait_front(CB_INF, INF_CAP);  // + merger f at 128..255
    TMEVU(4);
    tile_regs_acquire();
    mmw(CB_INF, MK_T, me.nm, MK_T, 1, NONE, 0);
    mmx(CB_CONST, C_E0, NONE, me.nm, 0);
    tile_regs_commit();
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t j = 0; j < me.nm; ++j) {
        pack_tile<true>(j, CB_OUT, j);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    TMEVP(5);
    cb_pop_front(CB_INF, INF_CAP);
    skip_w(me.mpad);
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
    me.m0 = get_arg_val<uint32_t>(A_M0);
    me.nm = get_arg_val<uint32_t>(A_NM);
    me.bpad = get_arg_val<uint32_t>(A_BPAD);
    me.mpad = get_arg_val<uint32_t>(A_MPAD);
    me.nit = get_arg_val<uint32_t>(A_NIT);
    for (uint32_t k = 0; k < 3; ++k) {
        me.it[k] = get_arg_val<uint32_t>(A_IT0 + k);
    }
    me.nl = get_common_arg_val<uint32_t>(C_NL);
    me.dump = get_common_arg_val<uint32_t>(C_DUMP);
    me.eps = get_common_arg_val<uint32_t>(C_EPS);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_INX, CB_W, CB_OUT);
    const bool full = me.nl == N_BLOCKS;
    const uint32_t mrg_tiles = get_arg_val<uint32_t>(A_NPM) * PAGE_TILES;
#ifdef MV_STREAM_ONLY  // timing arm: the weight stream alone
    if (me.band()) {
        uint32_t per = get_arg_val<uint32_t>(A_NPE) * PAGE_TILES + me.nl * get_arg_val<uint32_t>(A_NPB) * PAGE_TILES;
        if (full) {
            per += N_MRG * mrg_tiles;
        }
        skip_w(per);
    }
    return;
#endif
    cb_wait_front(CB_CONST, N_CONST);
    if (me.band()) {
        cb_wait_front(CB_TAB, RBK * 4);
        patch_embed(get_arg_val<uint32_t>(A_NPE) * PAGE_TILES - me.nx * PE_T);
    }
    bool have_stats = false;
    uint32_t d = 0;
    for (uint32_t l = 0; l < me.nl; ++l) {
#ifdef MV_PROF
        tslot = l == 1 ? 0 : l == 12 ? 1 : 0xFF;
        titem = 0;
#endif
        if (me.band()) {
            if (!have_stats) {
                stats_in(0);
            }
            qkv();
        }
        att();
        if (me.band()) {
            proj();
            stats_in(0);
            fc1();
            const bool last_run = l + 1 == me.nl;
            fc2(last_run && me.dump && !full);
            have_stats = false;
            if (full && d < N_MRG && l == (d == 0 ? 5u : d == 1 ? 11u : d == 2 ? 17u : 23u)) {
                const bool deep = d < 3;
#ifdef MV_PROF
                tmrg = d == 1;
#endif
                stats_in(deep ? 1 : 0);
                mrg_produce(deep);
                if (me.role & R_MRG) {
                    mrg_compute();
                } else {
                    skip_w(mrg_tiles);
                }
                if (deep) {
                    have_stats = true;  // block l + 1's LN1 uses the same statistics
                } else {
                    stats_pop();
                }
            }
        }
        if (full && d < N_MRG && l == (d == 0 ? 5u : d == 1 ? 11u : d == 2 ? 17u : 23u)) {
            ++d;
        }
    }
}
