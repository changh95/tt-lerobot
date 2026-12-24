// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DIT_PREP megakernel, TRISC: enc_vlm (2048->768 + LN) + 4 VLM cross K/V + 4 Image cross K/V.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "prep_defs.hpp"

#define NOINL __attribute__((noinline, noclone))

using namespace dpx;

namespace {

constexpr uint32_t C = get_compile_time_arg_val(CT_C);
#ifdef DP_FID
constexpr MathFidelity FID = static_cast<MathFidelity>(DP_FID);
#else
constexpr MathFidelity FID = MathFidelity::HiFi2;
#endif
constexpr MathFidelity HIFI4 = MathFidelity::HiFi4;

template <MathFidelity F = FID>
ALWI void mm_init_f(uint32_t in0, uint32_t in1) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0)));
}
template <MathFidelity F = FID>
ALWI void mm_f(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst)));
}
ALWI void mm_init_ct2(uint32_t in0, uint32_t in1) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, 2, 1, 1)));
}
ALWI void mm_ct2(uint32_t in0, uint32_t in1, uint32_t t0, uint32_t t1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, t0, t1, 2, 1, 1)));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(dst, 2, 1)));
}
NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
NOINL void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
NOINL void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile(a); }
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

NOINL void mmw1(uint32_t in0, uint32_t K, uint32_t nj) {
    if ((nj & 1u) == 0u && (ws.t & 1u) == 0u) {
        mm_init_ct2(in0, CB_W);
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t j = 0; j < nj; j += 2) {
                const uint32_t w = ws.next();
                mm_ct2(in0, CB_W, k, w, j);
                ws.done2();
            }
        }
    } else {
        mm_init_f(in0, CB_W);
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t j = 0; j < nj; ++j) {
                const uint32_t w = ws.next();
                mm_f(in0, CB_W, k, w, j);
                ws.done();
            }
        }
    }
    mm_init_f(CB_CONST, CB_W);
    for (uint32_t j = 0; j < nj; ++j) {
        const uint32_t w = ws.next();
        mm_f(CB_CONST, CB_W, C_E0, w, j);
        ws.done();
    }
}

NOINL void mmw2(uint32_t in0, uint32_t K, uint32_t nj) {
    mm_init_f(in0, CB_W);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t j = 0; j < nj; ++j) {
            const uint32_t w = ws.next();
            mm_f(in0, CB_W, k * 2, w, j);
            mm_f(in0, CB_W, k * 2 + 1, w, KV_SB + j);
            ws.done();
        }
    }
    mm_init_f(CB_CONST, CB_W);
    for (uint32_t j = 0; j < nj; ++j) {
        const uint32_t w = ws.next();
        mm_f(CB_CONST, CB_W, C_E0, w, j);
        mm_f(CB_CONST, CB_W, C_E0, w, KV_SB + j);
        ws.done();
    }
}

}  // namespace

void kernel_main() {
    const uint32_t ny = get_arg_val<uint32_t>(A_NY);
    const uint32_t nkv = get_arg_val<uint32_t>(A_NKV);
    const uint32_t pad = get_arg_val<uint32_t>(A_PAD);
    const uint32_t eps = get_common_arg_val<uint32_t>(C_EPS);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_HVLM, CB_W, CB_OUT);
    cb_wait_front(CB_CONST, N_CONST);
    cb_wait_front(CB_LN, 2 * NY_MAX);

    // Phase A.1: enc_vlm linear (2048 -> 768) + LN(768)
    cb_wait_front(CB_HVLM, VLM_T);
    tile_regs_acquire();
    mmw1(CB_HVLM, VLM_T, ny);
    tile_regs_commit();
    cb_reserve_back(CB_X, NY_MAX);
    tile_regs_wait();
    pack_reconfig_data_format(CB_X);
    for (uint32_t j = 0; j < ny; ++j) {
        pack_tile<true>(j, CB_X, j);
    }
    tile_regs_release();
    cb_push_back(CB_X, NY_MAX);
    cb_pop_front(CB_HVLM, VLM_T);

    // Partial sum & sumsq
    cb_wait_front(CB_X, NY_MAX);
    cb_reserve_back(CB_SUM, 2);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_X);
    copy_init(CB_X);
    for (uint32_t j = 0; j < ny; ++j) {
        copy_tile(CB_X, j, j);
    }
    fadd(0, 1, 3);
    fmul(0, 0, 4);
    fmul(1, 1, 7);
    fadd(4, 7, 4);
    if (ny > 2) {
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
    mm_init_f<HIFI4>(CB_SUM, CB_CONST);
    mm_f<HIFI4>(CB_SUM, CB_CONST, 0, C_L0, 0);
    mm_f<HIFI4>(CB_SUM, CB_CONST, 1, C_L1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_STO, 0);
    tile_regs_release();
    cb_push_back(CB_STO, 1);
    cb_pop_front(CB_SUM, 2);

    // Row stats -> mu, rstd
    cb_wait_front(CB_STAT, C_MAX);
    cb_reserve_back(CB_TOT, 1);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_STAT, CB_CONST);
    for (uint32_t c = 0; c < C; ++c) {
        mm_f<HIFI4>(CB_STAT, CB_CONST, c, C_IDENT, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_TOT, 0);
    tile_regs_release();
    cb_push_back(CB_TOT, 1);
    cb_pop_front(CB_STAT, C_MAX);

    cb_wait_front(CB_TOT, 1);
    cb_reserve_back(CB_MU, 2);
    tile_regs_acquire();
    mm_init_f<HIFI4>(CB_TOT, CB_CONST);
    mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B0, 0);
    mm_f<HIFI4>(CB_TOT, CB_CONST, 0, C_B1, 1);
    fmul(0, 0, 2);
    fsub(1, 2, 2);
    faddc(2, eps);
    frsqrt(2);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MU, 0);
    pack_to(2, CB_MU, 1);
    tile_regs_release();
    cb_push_back(CB_MU, 2);
    cb_pop_front(CB_TOT, 1);

    // Apply LN -> bf16 CB_OUT
    cb_wait_front(CB_MU, 2);
    cb_reserve_back(CB_OUT, OUT_CAP);
    tile_regs_acquire();
    load(CB_MU, 0, 4);
    load(CB_MU, 1, 5);
    reconfig_data_format_srca(CB_X);
    copy_init(CB_X);
    for (uint32_t j = 0; j < ny; ++j) {
        copy_tile(CB_X, j, j);
    }
    for (uint32_t j = 0; j < ny; ++j) {
        fsub(j, 4, j);
        fmul(j, 5, j);
        load(CB_LN, j, 6);
        load(CB_LN, NY_MAX + j, 7);
        fmul(j, 6, j);
        fadd(j, 7, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OUT);
    for (uint32_t j = 0; j < ny; ++j) {
        pack_tile<true>(j, CB_OUT, j);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, OUT_CAP);
    cb_pop_front(CB_MU, 2);
    cb_pop_front(CB_X, NY_MAX);
    cb_pop_front(CB_LN, 2 * NY_MAX);

    // Phase A.2: 4 VLM cross blocks' K & V (1 row tile per band, nkv <= 6 DST slots!)
    cb_wait_front(CB_CV, 2 * VIS_T);
    for (uint32_t bi = 0; bi < N_VLM_BLK; ++bi) {
        tile_regs_acquire();
        mmw1(CB_CV, VIS_T, nkv);
        tile_regs_commit();
        cb_reserve_back(CB_OUT, OUT_CAP);
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t j = 0; j < nkv; ++j) {
            pack_tile<true>(j, CB_OUT, j);
        }
        tile_regs_release();
        cb_push_back(CB_OUT, OUT_CAP);
    }
    cb_pop_front(CB_CV, 2 * VIS_T);

    // Phase B: 4 Image cross blocks' K & V (2 row tiles per band, sub-blocks of KV_SB = 3)
    cb_wait_front(CB_CV, 2 * VIS_T);
    for (uint32_t bi = 0; bi < N_IMG_BLK; ++bi) {
        for (uint32_t j0 = 0; j0 < nkv; j0 += KV_SB) {
            const uint32_t nb = (nkv - j0) < KV_SB ? (nkv - j0) : KV_SB;
            tile_regs_acquire();
            mmw2(CB_CV, VIS_T, nb);
            tile_regs_commit();
            cb_reserve_back(CB_OUT, OUT_CAP);
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT);
            for (uint32_t r = 0; r < 2; ++r) {
                for (uint32_t jj = 0; jj < nb; ++jj) {
                    pack_tile<true>(r * KV_SB + jj, CB_OUT, r * KV_SB + jj);
                }
            }
            tile_regs_release();
            cb_push_back(CB_OUT, OUT_CAP);
        }
    }
    cb_pop_front(CB_CV, 2 * VIS_T);

    // Drain trailing pad tiles
    for (uint32_t i = 0; i < pad; ++i) {
        ws.next();
        ws.done();
    }
}
