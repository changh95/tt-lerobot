// SPDX-License-Identifier: Apache-2.0
//
// LVA_VAE_ENC TRISC:
//   - OP_CONV (3x3x3 streaming causal, 3x3 s2, 3x1x1 time_s2, 1x1): ROW_MOP=true k_steps block matmuls @ HiFi2
//     on bfp8 + Associative FPU Shift + 3-Slot CB_ACC u-Ring + exact W=16/W=8 pad masks!
//   - OP_RMS: 5-tile batched RMSNorm + optional SiLU
//   - OP_AVGDOWN: 100% Pure-FPU 3D AvgDown3D (ft=1|2, fs=1|2, exact is_first=1 T=1 & is_first=0 even T!)
//   - OP_MID_ATTN: 8-row x 8-valid-tok SDPA (batched 4-tile softmax + ct_dim=5 P@V + VC_M8 pad mask)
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
#include "lva_vae_defs.hpp"

using namespace lva;
using namespace lvav;

namespace {

#ifdef LVAV_CONV_FID
constexpr MathFidelity CONV_FID = static_cast<MathFidelity>(LVAV_CONV_FID);
#else
constexpr MathFidelity CONV_FID = MathFidelity::HiFi2;
#endif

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

template <MathFidelity FID>
ALWI void mm_blk_init(uint32_t in0, uint32_t in1, uint32_t ct_dim, uint32_t kt_dim = 1) {
    reconfig_data_format(in1, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, 0, ct_dim, 1)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct_dim, 1, kt_dim)));
}
template <MathFidelity FID>
ALWI void mm_blk_kloop(
    uint32_t in0, uint32_t in1, uint32_t t0_base, uint32_t t1_base, uint32_t ct_dim, uint32_t kt_dim, uint32_t dst0 = 0) {
    for (uint32_t k = 0; k < kt_dim; ++k) {
        UNPACK((llk_unpack_AB_matmul(in0, in1, t0_base + k, t1_base + k * ct_dim, ct_dim, 1, kt_dim)));
        MATH((llk_math_matmul<FID, MM_THROTTLE>(dst0, ct_dim, 1)));
    }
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
LVA_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
LVA_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
LVA_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
LVA_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
LVA_NOINL void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
LVA_NOINL void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
LVA_NOINL void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile(a); }
LVA_NOINL void fexp(uint32_t a) { exp_tile_init<false>(); exp_tile<false>(a); }
LVA_NOINL void frecip(uint32_t a) { recip_tile_init(); recip_tile(a); }
LVA_NOINL void fsilu(uint32_t a) { silu_tile_init(); silu_tile(a); }
LVA_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, flags, cin_t, cblk, wint, woutt, hin, hout, row0, nwork, aux0, aux1, aux2, A;
};

LVA_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_N; ++i) f[i] = read_tile_value(CB_OPD, 0, i);
    cb_pop_front(CB_OPD, 1);
}

LVA_HOT void run_conv(const TOp& o) {
    if (o.nwork == 0) return;
    const uint32_t mode = o.flags & CF_MODE_MASK;
    const bool add_res = (o.flags & CF_ADD_RES) != 0;
    const bool is_first = (o.flags & CF_IS_FIRST) != 0;
    const uint32_t pad_mask = o.aux0;
    const uint32_t w_tiles_l1 = o.aux1;
    const uint32_t ring_s = o.aux2;
    const uint32_t row_tiles = o.wint * o.cin_t;
    const uint32_t out_row_tiles = o.woutt * o.cblk;
    const uint32_t A = o.A;

    const ConvLayout L = make_conv_layout(
        mode, add_res, o.wint, o.cin_t, o.woutt, o.cblk, w_tiles_l1, ring_s);

    cb_point(CB_W, A + L.w_off, w_tiles_l1, T8);
    cb_point(CB_IN0, A + L.in0_off, L.in0_tiles, T16);
    cb_point(CB_BIAS, cbase(CB_BIAS), o.cblk, T16);
    cb_point(CB_ROWRDY, cbase(CB_ROWRDY), ring_s, 16);
    if (add_res) cb_point(CB_RES, A + L.res_off, L.res_slots * out_row_tiles, T16);
    cb_point(CB_OUT, A + L.out_off, L.out_slots * out_row_tiles, T16);

    cb_wait_front(CB_W, w_tiles_l1);
    cb_wait_front(CB_BIAS, o.cblk);

    auto epilogue_and_pack = [&](uint32_t tx) {
        for (uint32_t j = 0; j < o.cblk; ++j) {
            load(CB_BIAS, j, 6);
            fadd(j, 6, j);
        }
        if (add_res) {
            for (uint32_t j = 0; j < o.cblk; ++j) {
                load(CB_RES, tx * o.cblk + j, 6);
                fadd(j, 6, j);
            }
        }
        if (pad_mask != 0 && tx + 1 == o.woutt) {
            load(CB_CONST, pad_mask, 7);
            for (uint32_t j = 0; j < o.cblk; ++j) fmul(j, 7, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < o.cblk; ++j) pack_to(j, CB_OUT, tx * o.cblk + j);
        tile_regs_release();
    };

    if (mode == CF_1X1 || mode == CF_TIME_S2) {
        const uint32_t nf = (mode == CF_TIME_S2) ? 3u : 1u;
        const uint32_t bundle_tiles = nf * row_tiles;
        for (uint32_t w = 0; w < o.nwork; ++w) {
            cb_wait_front(CB_ROWRDY, 1);
            if (add_res) cb_wait_front(CB_RES, out_row_tiles);
            cb_reserve_back(CB_OUT, out_row_tiles);

            const uint32_t slot_base = (w % ring_s) * bundle_tiles;
            for (uint32_t tx = 0; tx < o.woutt; ++tx) {
                tile_regs_acquire();
                mm_blk_init<CONV_FID>(CB_IN0, CB_W, o.cblk, o.cin_t);
                for (uint32_t dt = 0; dt < nf; ++dt) {
                    const uint32_t in_base = slot_base + dt * row_tiles + tx * o.cin_t;
                    const uint32_t w_base = dt * o.cin_t * o.cblk;
                    mm_blk_kloop<CONV_FID>(CB_IN0, CB_W, in_base, w_base, o.cblk, o.cin_t);
                }
                epilogue_and_pack(tx);
            }

            cb_push_back(CB_OUT, out_row_tiles);
            if (add_res) cb_pop_front(CB_RES, out_row_tiles);
            cb_pop_front(CB_ROWRDY, 1);
        }
    } else if (mode == CF_3X3_S2) {
        const uint32_t ct3 = 3u * o.cblk;
        const uint32_t n_acc = o.wint * ct3;
        cb_point(CB_ACC0, A + L.acc_off, n_acc, T32);

        uint32_t run_b0 = 0;
        uint32_t rem = o.nwork;
        uint32_t cur_row = o.row0;
        while (rem > 0) {
            const uint32_t bf = cur_row / o.hout;
            const uint32_t oy0 = cur_row - bf * o.hout;
            const uint32_t left = o.hout - oy0;
            const uint32_t run_len = (rem < left) ? rem : left;

            const uint32_t r_first = 2u * oy0;
            const uint32_t r_last_raw = 2u * (oy0 + run_len - 1u) + 2u;
            const uint32_t r_last = (r_last_raw < o.hin) ? r_last_raw : (o.hin - 1u);
            const uint32_t n_in_bundles = r_last - r_first + 1u;
            uint32_t popped = 0;

            for (uint32_t w = 0; w < run_len; ++w) {
                const uint32_t oy = oy0 + w;
                const uint32_t iy0 = 2u * oy;
                const uint32_t n_need = (iy0 + 2u < o.hin) ? 3u : 2u;
                int32_t dy_slot[3] = {-1, -1, -1};
                dy_slot[0] = (int32_t)((run_b0 + (iy0 - r_first)) % ring_s);
                dy_slot[1] = (int32_t)((run_b0 + (iy0 + 1u - r_first)) % ring_s);
                if (iy0 + 2u < o.hin) dy_slot[2] = (int32_t)((run_b0 + (iy0 + 2u - r_first)) % ring_s);

                cb_wait_front(CB_ROWRDY, n_need);

                cb_reserve_back(CB_ACC0, n_acc);
                for (uint32_t u = 0; u < o.wint; ++u) {
                    tile_regs_acquire();
                    mm_blk_init<CONV_FID>(CB_IN0, CB_W, ct3, o.cin_t);
                    for (uint32_t dy = 0; dy < 3; ++dy) {
                        if (dy_slot[dy] < 0) continue;
                        const uint32_t in_base = (uint32_t)dy_slot[dy] * row_tiles + u * o.cin_t;
                        const uint32_t w_base = dy * o.cin_t * ct3;
                        mm_blk_kloop<CONV_FID>(CB_IN0, CB_W, in_base, w_base, ct3, o.cin_t);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t c = 0; c < ct3; ++c) pack_to(c, CB_ACC0, u * ct3 + c);
                    tile_regs_release();
                }
                cb_push_back(CB_ACC0, n_acc);

                if (w + 1u < run_len) {
                    cb_pop_front(CB_ROWRDY, 2);
                    popped += 2;
                }

                cb_wait_front(CB_ACC0, n_acc);
                cb_reserve_back(CB_OUT, out_row_tiles);
                for (uint32_t tx = 0; tx < o.woutt; ++tx) {
                    tile_regs_acquire();
                    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC0);
                    const uint32_t u0 = 2u * tx, u1 = u0 + 1u, u2 = u0 + 2u;
                    for (uint32_t j = 0; j < o.cblk; ++j) {
                        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC0, VC_D_EV0, u0 * ct3 + j, j);
                        if (u1 < o.wint) mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC0, VC_D_EV1, u1 * ct3 + j, j);
                        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC0, VC_D_OD0, u0 * ct3 + o.cblk + j, j);
                        if (u1 < o.wint) mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC0, VC_D_OD1, u1 * ct3 + o.cblk + j, j);
                        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC0, VC_D2_A, u0 * ct3 + 2u * o.cblk + j, j);
                        if (u1 < o.wint) mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC0, VC_D2_B, u1 * ct3 + 2u * o.cblk + j, j);
                        if (u2 < o.wint) mm_f<MathFidelity::HiFi4>(CB_CONST, CB_ACC0, VC_E_31_0, u2 * ct3 + 2u * o.cblk + j, j);
                    }
                    epilogue_and_pack(tx);
                }
                cb_push_back(CB_OUT, out_row_tiles);
                cb_pop_front(CB_ACC0, n_acc);
            }

            if (popped < n_in_bundles) cb_pop_front(CB_ROWRDY, n_in_bundles - popped);
            run_b0 += n_in_bundles;
            cur_row += run_len;
            rem -= run_len;
        }
    } else {
        // CF_3X3X3: 27-tap streaming 3D Causal Conv3d with Associative FPU Shift!
        const uint32_t ct3 = 3u * o.cblk;
        const uint32_t bundle_tiles = 3u * row_tiles;
        const uint32_t acb[3] = {CB_ACC0, CB_ACC1, CB_ACC2};
        const uint32_t n_acc_slots = (o.wint < 3u) ? o.wint : 3u;
        for (uint32_t s = 0; s < n_acc_slots; ++s) {
            cb_point(acb[s], A + L.acc_off + s * ct3 * T32, ct3, T32);
        }

        auto pass2_tx = [&](uint32_t tx, uint32_t cb_l, uint32_t cb_c, uint32_t cb_r) {
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, cb_c);
            for (uint32_t j = 0; j < o.cblk; ++j) {
                mm_f<MathFidelity::HiFi4>(CB_CONST, cb_c, VC_IDENT, j, j);
                mm_f<MathFidelity::HiFi4>(CB_CONST, cb_c, VC_S_DN, o.cblk + j, j);
                if (cb_l != 0xFFu) mm_f<MathFidelity::HiFi4>(CB_CONST, cb_l, VC_E_0_31, o.cblk + j, j);
                mm_f<MathFidelity::HiFi4>(CB_CONST, cb_c, VC_S_UP, 2u * o.cblk + j, j);
                if (cb_r != 0xFFu) mm_f<MathFidelity::HiFi4>(CB_CONST, cb_r, VC_E_31_0, 2u * o.cblk + j, j);
            }
            epilogue_and_pack(tx);
        };

        const uint32_t dt_start = is_first ? 2u : 0u;
        uint32_t run_b0 = 0;
        uint32_t rem = o.nwork;
        uint32_t cur_row = o.row0;
        while (rem > 0) {
            const uint32_t bf = cur_row / o.hout;
            const uint32_t oy0 = cur_row - bf * o.hout;
            const uint32_t left = o.hout - oy0;
            const uint32_t run_len = (rem < left) ? rem : left;

            const uint32_t r_first = (oy0 > 0) ? (oy0 - 1u) : 0u;
            const uint32_t r_last_raw = oy0 + run_len;
            const uint32_t r_last = (r_last_raw < o.hin) ? r_last_raw : (o.hin - 1u);
            const uint32_t n_in_bundles = r_last - r_first + 1u;
            uint32_t popped = 0;

            for (uint32_t w = 0; w < run_len; ++w) {
                const uint32_t oy = oy0 + w;
                uint32_t n_need;
                int32_t dy_slot[3] = {-1, -1, -1};
                if (oy == 0) {
                    n_need = (1u < o.hin) ? 2u : 1u;
                    dy_slot[1] = (int32_t)(run_b0 % ring_s);
                    if (1u < o.hin) dy_slot[2] = (int32_t)((run_b0 + 1u) % ring_s);
                } else {
                    n_need = (oy + 1u < o.hin) ? 3u : 2u;
                    dy_slot[0] = (int32_t)((run_b0 + (oy - 1u - r_first)) % ring_s);
                    dy_slot[1] = (int32_t)((run_b0 + (oy - r_first)) % ring_s);
                    if (oy + 1u < o.hin) dy_slot[2] = (int32_t)((run_b0 + (oy + 1u - r_first)) % ring_s);
                }

                cb_wait_front(CB_ROWRDY, n_need);

                auto pass1_u = [&](uint32_t u, uint32_t acc_cb) {
                    tile_regs_acquire();
                    mm_blk_init<CONV_FID>(CB_IN0, CB_W, ct3, o.cin_t);
                    for (uint32_t dt = dt_start; dt < 3; ++dt) {
                        for (uint32_t dy = 0; dy < 3; ++dy) {
                            if (dy_slot[dy] < 0) continue;
                            const uint32_t in_base =
                                (uint32_t)dy_slot[dy] * bundle_tiles + dt * row_tiles + u * o.cin_t;
                            const uint32_t w_base = (dt * 3u + dy) * o.cin_t * ct3;
                            mm_blk_kloop<CONV_FID>(CB_IN0, CB_W, in_base, w_base, ct3, o.cin_t);
                        }
                    }
                    tile_regs_commit();
                    cb_reserve_back(acc_cb, ct3);
                    tile_regs_wait();
                    for (uint32_t c = 0; c < ct3; ++c) pack_to(c, acc_cb, c);
                    tile_regs_release();
                    cb_push_back(acc_cb, ct3);
                };

                if (o.wint == 1u) {
                    pass1_u(0, acb[0]);
                    if (oy > 0) {
                        cb_pop_front(CB_ROWRDY, 1);
                        ++popped;
                    }
                    cb_wait_front(acb[0], ct3);
                    if (add_res) cb_wait_front(CB_RES, out_row_tiles);
                    cb_reserve_back(CB_OUT, out_row_tiles);
                    pass2_tx(0, 0xFFu, acb[0], 0xFFu);
                    cb_pop_front(acb[0], ct3);
                } else {
                    // o.wint == 2u
                    pass1_u(0, acb[0]);
                    pass1_u(1, acb[1]);
                    if (oy > 0) {
                        cb_pop_front(CB_ROWRDY, 1);
                        ++popped;
                    }
                    cb_wait_front(acb[0], ct3);
                    cb_wait_front(acb[1], ct3);
                    if (add_res) cb_wait_front(CB_RES, out_row_tiles);
                    cb_reserve_back(CB_OUT, out_row_tiles);
                    pass2_tx(0, 0xFFu, acb[0], acb[1]);
                    pass2_tx(1, acb[0], acb[1], 0xFFu);
                    cb_pop_front(acb[0], ct3);
                    cb_pop_front(acb[1], ct3);
                }

                cb_push_back(CB_OUT, out_row_tiles);
                if (add_res) cb_pop_front(CB_RES, out_row_tiles);
            }

            if (popped < n_in_bundles) cb_pop_front(CB_ROWRDY, n_in_bundles - popped);
            run_b0 += n_in_bundles;
            cur_row += run_len;
            rem -= run_len;
        }
    }

    cb_pop_front(CB_W, w_tiles_l1);
    cb_pop_front(CB_BIAS, o.cblk);
}

LVA_HOT void run_rms(const TOp& o) {
    if (o.nwork == 0) return;
    const bool do_silu = (o.flags != 0);
    const uint32_t A = o.A;
    cb_point(CB_GAM, A + RM_GAM, o.cin_t, T16);
    cb_point(CB_IN0, A + RM_IN0, 2 * o.cin_t, T16);
    cb_point(CB_SQ, A + RM_SQ, 1, T32);
    cb_point(CB_RSTD, A + RM_RSTD, 1, T32);
    cb_point(CB_OUT, A + RM_OUT, 2 * o.cin_t, T16);
    cb_wait_front(CB_GAM, o.cin_t);

    for (uint32_t w = 0; w < o.nwork; ++w) {
        cb_wait_front(CB_IN0, o.cin_t);

        cb_reserve_back(CB_SQ, 1);
        tile_regs_acquire();
        mul_acc_init(CB_IN0, CB_IN0);
        for (uint32_t k = 0; k < o.cin_t; ++k) mul_acc(CB_IN0, CB_IN0, k, k, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_SQ, 0);
        tile_regs_release();
        cb_push_back(CB_SQ, 1);

        cb_wait_front(CB_SQ, 1);
        cb_reserve_back(CB_RSTD, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_SQ, CB_CONST);
        mm_f<MathFidelity::HiFi4>(CB_SQ, CB_CONST, 0, VC_ONES, 0);
        fscale(0, o.aux0);
        faddc(0, o.aux1);
        frsqrt(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_RSTD, 0);
        tile_regs_release();
        cb_push_back(CB_RSTD, 1);
        cb_pop_front(CB_SQ, 1);

        cb_wait_front(CB_RSTD, 1);
        cb_reserve_back(CB_OUT, o.cin_t);
        for (uint32_t k0 = 0; k0 < o.cin_t; k0 += 5) {
            const uint32_t nb = (k0 + 5 <= o.cin_t) ? 5 : (o.cin_t - k0);
            tile_regs_acquire();
            load(CB_RSTD, 0, 5);
            for (uint32_t j = 0; j < nb; ++j) {
                load(CB_IN0, k0 + j, j);
                load(CB_GAM, k0 + j, 6);
                fmul(j, 5, j);
                fmul(j, 6, j);
                if (do_silu) fsilu(j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nb; ++j) pack_to(j, CB_OUT, k0 + j);
            tile_regs_release();
        }
        cb_push_back(CB_OUT, o.cin_t);
        cb_pop_front(CB_RSTD, 1);
        cb_pop_front(CB_IN0, o.cin_t);
    }

    cb_pop_front(CB_GAM, o.cin_t);
}

LVA_HOT void run_avgdown(const TOp& o) {
    if (o.nwork == 0) return;
    const uint32_t ft = o.flags & 3u;  // 1 or 2
    const bool is_first = (o.flags & CF_IS_FIRST) != 0;
    const uint32_t fs = o.aux0;        // 1 or 2
    const uint32_t in_per = (fs == 1) ? 1u : ((ft == 1) ? 4u : 8u);
    const uint32_t frame_out_sp = o.hout * o.woutt;
    const uint32_t A = o.A;

    cb_point(CB_IN0, A + AD_IN0, 2 * in_per, T16);
    cb_point(CB_RES, A + AD_RES, 2 * ft, T16);
    cb_point(CB_M, A + AD_AVG, 2, T16);
    cb_point(CB_OUT, A + AD_OUT, 2 * ft, T16);

    for (uint32_t wi = 0; wi < o.nwork; ++wi) {
        const uint32_t it = o.row0 + wi * NCORES;
        const uint32_t sp = it / o.cin_t;
        const uint32_t bf = sp / frame_out_sp;
        const uint32_t rem = sp - bf * frame_out_sp;
        const uint32_t oy = rem / o.woutt;
        const uint32_t tx = rem - oy * o.woutt;
        const bool has_right = (2u * tx + 1u < o.wint);

        cb_wait_front(CB_IN0, in_per);
        cb_wait_front(CB_RES, ft);

        if (fs == 1u) {
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            load(CB_IN0, 0, 0);
            load(CB_RES, 0, 1);
            fadd(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_OUT, 0);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        } else if (ft == 1u) {
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 0, 0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 1, 0);
            if (has_right) {
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 2, 0);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 3, 0);
            }
            load(CB_RES, 0, 1);
            fadd(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_OUT, 0);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        } else if (is_first) {
            // ft == 2, chunk 0 (T=1): odd channels += avg2x2(frame 0), even channels += 0!
            cb_reserve_back(CB_M, 1);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 0, 0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 1, 0);
            if (has_right) {
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 2, 0);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 3, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_M, 0);
            tile_regs_release();
            cb_push_back(CB_M, 1);

            cb_wait_front(CB_M, 1);
            cb_reserve_back(CB_OUT, 2);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_M, CB_CONST);
            mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, VC_D_OD0, 0);
            mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, VC_D_OD1, 1);
            load(CB_RES, 0, 2);
            load(CB_RES, 1, 3);
            fadd(0, 2, 0);
            fadd(1, 3, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_OUT, 0);
            pack_to(1, CB_OUT, 1);
            tile_regs_release();
            cb_push_back(CB_OUT, 2);
            cb_pop_front(CB_M, 1);
        } else {
            // ft == 2, streaming chunk >= 1 (even T): even += avg2x2(2*ot), odd += avg2x2(2*ot+1)!
            cb_reserve_back(CB_M, 2);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 0, 0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 1, 0);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 4, 1);
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG0, 5, 1);
            if (has_right) {
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 2, 0);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 3, 0);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 6, 1);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_IN0, VC_AVG1, 7, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_M, 0);
            pack_to(1, CB_M, 1);
            tile_regs_release();
            cb_push_back(CB_M, 2);

            cb_wait_front(CB_M, 2);
            cb_reserve_back(CB_OUT, 2);
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_M, CB_CONST);
            mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, VC_D_EV0, 0);
            mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 1, VC_D_OD0, 0);
            mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, VC_D_EV1, 1);
            mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 1, VC_D_OD1, 1);
            load(CB_RES, 0, 2);
            load(CB_RES, 1, 3);
            fadd(0, 2, 0);
            fadd(1, 3, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, CB_OUT, 0);
            pack_to(1, CB_OUT, 1);
            tile_regs_release();
            cb_push_back(CB_OUT, 2);
            cb_pop_front(CB_M, 2);
        }

        cb_pop_front(CB_IN0, in_per);
        cb_pop_front(CB_RES, ft);
    }
}

LVA_HOT void run_mid_attn(const TOp& o) {
    if (o.nwork == 0) return;
    const uint32_t A = o.A;
    cb_point(CB_Q, A + MA_Q, 20, T16);
    cb_point(CB_K, A + MA_K, 40, T16);
    cb_point(CB_V, A + MA_V, 160, T16);
    cb_point(CB_SC, A + MA_SC, 8, T16);
    cb_point(CB_M, A + MA_M, 1, T16);
    cb_point(CB_MF, A + MA_MF, 1, T32);
    cb_point(CB_PF, A + MA_PF, 8, T32);
    cb_point(CB_OUT, A + MA_OUT, 20, T16);

    cb_wait_front(CB_Q, 20);

    // 1) Scores: S[0..7] = Q @ K[kt]^T + VC_MSK8
    cb_reserve_back(CB_SC, 8);
    for (uint32_t kt = 0; kt < 8; ++kt) {
        cb_wait_front(CB_K, 20);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi3>(CB_Q, CB_K, 1);
        for (uint32_t d = 0; d < 20; ++d) mm_f<MathFidelity::HiFi3>(CB_Q, CB_K, d, d, 0);
        load(CB_CONST, VC_MSK8, 1);
        fadd(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_SC, kt);
        tile_regs_release();
        cb_pop_front(CB_K, 20);
    }
    cb_push_back(CB_SC, 8);
    cb_pop_front(CB_Q, 20);

    // 2) Row max -> broadcast col 0 -> CB_MF
    cb_wait_front(CB_SC, 8);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_SC, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
    for (uint32_t kt = 0; kt < 8; ++kt) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, kt, VC_ONES, 0);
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
    mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, VC_E0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);
    cb_pop_front(CB_M, 1);

    // 3) P_u[0..7] = exp(S - m) (2 batches of 4 tiles)
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_PF, 8);
    for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        for (uint32_t j = 0; j < 4; ++j) {
            load(CB_SC, k0 + j, j);
            fsub(j, 7, j);
            fexp(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) pack_to(j, CB_PF, k0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_PF, 8);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_SC, 8);

    // 4) inv_l = recip(sum P_u)
    cb_wait_front(CB_PF, 8);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
    for (uint32_t kt = 0; kt < 8; ++kt) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, VC_ONES, 0);
    frecip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    // 5) P[0..7] = P_u * inv_l (2 batches of 4)
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_SC, 8);
    for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
        tile_regs_acquire();
        load(CB_MF, 0, 7);
        for (uint32_t j = 0; j < 4; ++j) {
            load(CB_PF, k0 + j, j);
            fmul(j, 7, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) pack_to(j, CB_SC, k0 + j);
        tile_regs_release();
    }
    cb_push_back(CB_SC, 8);
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_PF, 8);

    // 6) O = (P @ V) * VC_M8 (ct_dim=5 block matmuls, keeping rows 8..31 strictly zero!)
    cb_wait_front(CB_SC, 8);
    cb_wait_front(CB_V, 160);
    for (uint32_t d0 = 0; d0 < 20; d0 += 5) {
        tile_regs_acquire();
        mm_blk_init<MathFidelity::HiFi3>(CB_SC, CB_V, 5, 8);
        for (uint32_t kt = 0; kt < 8; ++kt) {
            UNPACK((llk_unpack_AB_matmul(CB_SC, CB_V, kt, kt * 20 + d0, 5, 1, 8)));
            MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE>(0, 5, 1)));
        }
        load(CB_CONST, VC_M8, 7);
        for (uint32_t j = 0; j < 5; ++j) fmul(j, 7, j);
        tile_regs_commit();
        cb_reserve_back(CB_OUT, 5);
        tile_regs_wait();
        for (uint32_t j = 0; j < 5; ++j) pack_to(j, CB_OUT, j);
        tile_regs_release();
        cb_push_back(CB_OUT, 5);
    }
    cb_pop_front(CB_V, 160);
    cb_pop_front(CB_SC, 8);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_IN0, CB_W, CB_OUT);
    cb_wait_front(CB_CONST, VC_N);

    while (true) {
        TOp o;
        read_opd(o);
        if (o.kind == OP_DONE) break;
        switch (o.kind) {
            case OP_CONV:      run_conv(o); break;
            case OP_RMS:       run_rms(o); break;
            case OP_AVGDOWN:   run_avgdown(o); break;
            case OP_MID_ATTN:  run_mid_attn(o); break;
            case OP_CACHE_UPD: break;
            default: break;
        }
    }
}
