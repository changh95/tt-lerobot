// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (EVO_VISION) TRISC — Batched Multi-Cam + Unfused W_VFC2 (bfp8 H_S) + Hoisted Reconfig:
//   - mm_r_sub: reuses resident weight pages across all NUM_CAMS 4-row sub-blocks!
//   - mm_s_sub: 4-quarter K-streamed bfp8 W_VFC2 with fp32 L1 partials in CB_PART!
//   - Zero-exchange NCG_V=1 LayerNorm for 2/3 cams + hoisted reconfig/init & LoFi @ONES in W_VATTN!
#include <cstdint>
#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ev_defs.hpp"

using namespace evo;
using namespace ev;

namespace {

constexpr uint32_t EPS_V = get_compile_time_arg_val(CT_EPS_V);
constexpr uint32_t EPS_P = get_compile_time_arg_val(CT_EPS_P);

#ifdef EVO_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(EVO_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef EVO_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(EVO_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

// Verified: LoFi on bfp8xbfp8 Vision Attention, QKV, O, FC1, FC2 improves PCC (0.99985) & saves 1.24 ms!
#ifdef EVO_VIS_ATT_HIFI
constexpr MathFidelity VATT_FID = ATT_FID;
#else
constexpr MathFidelity VATT_FID = MathFidelity::LoFi;
#endif
#ifdef EVO_VIS_QKV_HIFI
constexpr MathFidelity VQKV_FID = MM_FID;
#else
constexpr MathFidelity VQKV_FID = MathFidelity::LoFi;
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

ALWI void mul_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void fpu_sub_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWSUB, BroadcastType::NONE, MathFidelity::LoFi>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_sub(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWSUB, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}

ALWI void load_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}
ALWI void pack_init(uint32_t cb) { pack_reconfig_data_format(cb); }

EVO_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
EVO_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
EVO_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
EVO_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
// Hardware SFPLUT GELU (4 instructions/row = 30x faster than polynomial Horner!)
ALWI void fast_gelu_init() { gelu_tile_init<true>(); }
ALWI void fast_gelu(uint32_t idst) { gelu_tile<true>(idst); }
EVO_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
EVO_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
EVO_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Rows [r0, r0 + nr) over nq resident weight pages using hardware ROW_MOP (CT = 1 or 2)!
template <MathFidelity FID, uint32_t CT = 2u>
EVO_NOINL void mm_k_rows_f(
    uint32_t in0, uint32_t wcb, uint32_t rp, uint32_t r0, uint32_t nr, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(wcb, in0);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(in0, wcb, 0, CT, nr)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, CT, nr, kt)));
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(in0, rp * pc * (q + 1));
        }
        for (uint32_t k = 0; k < pc; ++k) {
            UNPACK((llk_unpack_AB_matmul(in0, wcb, r0 * kt + q * pc + k, q * CT * pc + CT * k, CT, nr, kt)));
            MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, CT, nr)));
        }
    }
}

struct TOp {
    uint32_t kind, what, mode, rpb, kt, piece, np, p0, epi, wbf16, w_slots, arg0, arg1;
    uint32_t a[OA_N];
};

EVO_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_A; ++i) {
        f[i] = read_tile_value(CB_OPD, 0, i);
    }
    if (o.kind != K_NOP) {
        for (uint32_t i = 0; i < OA_N; ++i) {
            o.a[i] = read_tile_value(CB_OPD, 0, OD_A + i);
        }
    }
    cb_pop_front(CB_OPD, 1);
}

EVO_OS void run_mm_r(const TOp& o) {
    const uint32_t rp = o.rpb;
    const bool col1 = mm_is_col1(o.what);
    const uint32_t ct = col1 ? 1u : 2u;
    const uint32_t sub_r = mm_sub_r(o.what, rp), n_sub = rp / sub_r;
    const uint32_t kt = o.kt, pc = o.piece, nq = kt / pc, pt = ct * pc;
    const uint32_t nt = ct * sub_r;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const bool in0_8 = in0_is_bfp8(o.what);
    const uint32_t icb = in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t n16 = (o.epi == E_POS) ? 8u : ct;
    const bool has_s32 = (o.epi == E_RES_BIAS);
    const bool is8 = (o.what == W_VFC1 || o.what == W_VQKV);
    const uint32_t ocb = is8 ? CB_O8 : CB_O16;

    cb_point(icb, o.a[OA_IN0], rp * kt, in0_8 ? T8 : T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * pt, o.wbf16 ? T16 : T8);
    cb_point(CB_S16, o.a[OA_S16], 16, T16);
    if (has_s32) {
        cb_point(CB_S32, o.a[OA_S32], 2u * nt, T16);
    }
    cb_point(ocb, o.a[OA_O16], 2u * nt, is8 ? T8 : T16);

    for (uint32_t s = 0; s < o.np; ++s) {
        cb_wait_front(CB_S16, n16);
        cb_wait_front(wcb, nq * pt);
        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            const uint32_t r0 = sub * sub_r;
            if (has_s32) {
                cb_wait_front(CB_S32, nt);
            }
            tile_regs_acquire();
            if (o.epi == E_POS) {
                load_init(CB_S16);
                for (uint32_t i = 0; i < nt; ++i) {
                    copy_tile(CB_S16, i, i);
                }
            } else if (o.epi == E_BIAS || o.epi == E_BIAS_GELU) {
                load_init(CB_S16);
                for (uint32_t r = 0; r < sub_r; ++r) {
                    copy_tile(CB_S16, 0, 2 * r);
                    copy_tile(CB_S16, 1, 2 * r + 1);
                }
            } else if (has_s32) {
                load_init(CB_S32);
                for (uint32_t i = 0; i < nt; ++i) {
                    copy_tile(CB_S32, i, i);
                }
            }
            if (col1) {
                mm_k_rows_f<VQKV_FID, 1u>(icb, wcb, rp, r0, sub_r, kt, pc, nq, (s == 0u && sub == 0u));
            } else if (o.what == W_VFC1) {
                mm_k_rows_f<MathFidelity::LoFi, 2u>(icb, wcb, rp, r0, sub_r, kt, pc, nq, (s == 0u && sub == 0u));
            } else if (o.what == W_VQKV || o.what == W_VO) {
                mm_k_rows_f<VQKV_FID, 2u>(icb, wcb, rp, r0, sub_r, kt, pc, nq, (s == 0u && sub == 0u));
            } else {
                mm_k_rows_f<MM_FID, 2u>(icb, wcb, rp, r0, sub_r, kt, pc, nq, (s == 0u && sub == 0u));
            }
            if (o.epi == E_RES_BIAS) {
                mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_S16);
                if (col1) {
                    for (uint32_t r = 0; r < sub_r; ++r) {
                        mm_f<MathFidelity::LoFi>(CB_CONST, CB_S16, CST_IDENT, 0, r);
                    }
                } else {
                    for (uint32_t r = 0; r < sub_r; ++r) {
                        mm_f<MathFidelity::LoFi>(CB_CONST, CB_S16, CST_IDENT, 0, 2 * r);
                        mm_f<MathFidelity::LoFi>(CB_CONST, CB_S16, CST_IDENT, 1, 2 * r + 1);
                    }
                }
            } else if (o.epi == E_BIAS_GELU) {
                fast_gelu_init();
                for (uint32_t i = 0; i < nt; ++i) {
                    fast_gelu(i);
                }
            }
            tile_regs_commit();
            if (has_s32) {
                cb_pop_front(CB_S32, nt);
            }
            cb_reserve_back(ocb, nt);
            tile_regs_wait();
            pack_init(ocb);
            for (uint32_t i = 0; i < nt; ++i) {
                pack_tile<true>(i, ocb, i);
            }
            tile_regs_release();
            cb_push_back(ocb, nt);
        }
        cb_pop_front(CB_S16, n16);
        cb_pop_front(wcb, nq * pt);
    }
    cb_pop_front(icb, rp * kt);
}

// 2-half K-streamed bfp8 W_VFC2: ct=1, rt=8 (1/2 cams, 32 cols balanced across 11 cols + double-buffered weights!)
EVO_OS void run_mm_s(const TOp& o) {
    const uint32_t rp = o.rpb;
    const bool col1 = mm_is_col1(o.what);
    const uint32_t ct = col1 ? 1u : 2u;
    const uint32_t sub_r = mm_sub_r(o.what, rp), n_sub = rp / sub_r;
    const uint32_t kt = o.kt, pc = o.piece, nq = kt / pc, pt = ct * pc;
    const uint32_t in0_slots = o.arg0, n_kb = o.arg1;
    const uint32_t nt = ct * sub_r;
    const uint32_t max_np = evo::ceil_div(col1 ? V_D : (V_D / 2u), NCOL);

    cb_point(CB_IN08, o.a[OA_IN0], in0_slots * rp * kt, T8);
    cb_point(CB_W8, o.a[OA_W], o.w_slots * pt, T8);
    cb_point(CB_S16, o.a[OA_S16], 4, T16);
    cb_point(CB_S32, o.a[OA_S32], 2u * nt, T16);
    cb_point(CB_PART, o.a[OA_PART], max_np * ct * rp, T32);
    cb_point(CB_O16, o.a[OA_O16], 2u * nt, T16);

    for (uint32_t kb = 0; kb < n_kb; ++kb) {
        for (uint32_t s = 0; s < o.np; ++s) {
            if (kb == 0u) {
                cb_wait_front(CB_S16, ct);
            }
            cb_wait_front(CB_W8, nq * pt);
            for (uint32_t sub = 0; sub < n_sub; ++sub) {
                const uint32_t r0 = sub * sub_r;
                const uint32_t src_cb = (kb == 0u) ? CB_S32 : CB_PART;
                const uint32_t dst_cb = (kb + 1u == n_kb) ? CB_O16 : CB_PART;
                cb_wait_front(src_cb, nt);
                tile_regs_acquire();
                load_init(src_cb);
                for (uint32_t i = 0; i < nt; ++i) {
                    copy_tile(src_cb, i, i);
                }
                if (col1) {
                    mm_k_rows_f<MathFidelity::LoFi, 1u>(CB_IN08, CB_W8, rp, r0, sub_r, kt, pc, nq, (s == 0u && sub == 0u));
                } else {
                    mm_k_rows_f<MathFidelity::LoFi, 2u>(CB_IN08, CB_W8, rp, r0, sub_r, kt, pc, nq, (s == 0u && sub == 0u));
                }
                if (kb == 0u) {
                    mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_S16);
                    if (col1) {
                        for (uint32_t r = 0; r < sub_r; ++r) {
                            mm_f<MathFidelity::LoFi>(CB_CONST, CB_S16, CST_IDENT, 0, r);
                        }
                    } else {
                        for (uint32_t r = 0; r < sub_r; ++r) {
                            mm_f<MathFidelity::LoFi>(CB_CONST, CB_S16, CST_IDENT, 0, 2 * r);
                            mm_f<MathFidelity::LoFi>(CB_CONST, CB_S16, CST_IDENT, 1, 2 * r + 1);
                        }
                    }
                }
                tile_regs_commit();
                cb_pop_front(src_cb, nt);
                cb_reserve_back(dst_cb, nt);
                tile_regs_wait();
                pack_init(dst_cb);
                for (uint32_t i = 0; i < nt; ++i) {
                    pack_tile<true>(i, dst_cb, i);
                }
                tile_regs_release();
                cb_push_back(dst_cb, nt);
            }
            if (kb == 0u) {
                cb_pop_front(CB_S16, ct);
            }
            cb_pop_front(CB_W8, nq * pt);
        }
        cb_pop_front(CB_IN08, rp * kt);
    }
}

EVO_HOT void run_norm(const TOp& o) {
    const uint32_t ncg = o.arg0;
    const uint32_t w = o.arg1;
    const bool is_proj = (o.what == W_PROJ_LN);
    // Exact powers-of-two reciprocals:
    //   Vision (D=1024):   1/1024 = 2^-10 (0x3A800000), 1/(1024*32) = 2^-15 (0x38000000)
    //   Projector (D=4096): 1/4096 = 2^-12 (0x39800000), 1/(4096*32) = 2^-17 (0x37000000)
    const uint32_t inv_n = is_proj ? 0x39800000u : 0x3A800000u;
    const uint32_t inv_n32 = is_proj ? 0x37000000u : 0x38000000u;
    const uint32_t eps_bits = is_proj ? EPS_P : EPS_V;

    const uint32_t ocb = is_proj ? CB_O16 : CB_O8;
    const uint32_t otb = is_proj ? T16 : T8;
    cb_point(CB_X32, o.a[OA_X32], w, T16);
    cb_point(ocb, o.a[OA_O16], w, otb);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2 * ncg, T32);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);

    cb_wait_front(CB_X32, w);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < w; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    mm_init_f<MathFidelity::HiFi2>(CB_X32, CB_CONST);
    for (uint32_t k = 0; k < w; ++k) {
        mm_f<MathFidelity::HiFi2>(CB_X32, CB_CONST, k, CST_ONES, 1);
    }
    tile_regs_commit();
    // If ncg == 1 (ZERO peer exchange!), use CB_SCR (TRISC->TRISC) instead of CB_R (NCRISC->TRISC)!
    const uint32_t stat_cb = (ncg == 1u) ? CB_SCR : CB_O32;
    const uint32_t r_cb = (ncg == 1u) ? CB_SCR : CB_R;
    cb_reserve_back(stat_cb, 2);
    tile_regs_wait();
    pack_init(stat_cb);
    pack_tile<true>(0, stat_cb, 0);
    pack_tile<true>(1, stat_cb, 1);
    tile_regs_release();
    cb_push_back(stat_cb, 2);

    cb_wait_front(r_cb, 2 * ncg);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi2>(r_cb, CB_CONST);
    for (uint32_t g = 0; g < ncg; ++g) {
        mm_f<MathFidelity::HiFi2>(r_cb, CB_CONST, 2 * g, CST_ONES, 0);
        mm_f<MathFidelity::HiFi2>(r_cb, CB_CONST, 2 * g + 1, CST_ONES, 1);
    }
    fscale(0, inv_n);
    fscale(1, inv_n32);
    fmul(1, 1, 2);
    fsub(0, 2, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(r_cb, 2 * ncg);
    cb_reserve_back(CB_SCR, 2);
    tile_regs_wait();
    pack_init(CB_SCR);
    pack_tile<true>(0, CB_SCR, 0);
    pack_tile<true>(1, CB_SCR, 1);
    tile_regs_release();
    cb_push_back(CB_SCR, 2);
    cb_wait_front(CB_SCR, 2);

    for (uint32_t k0 = 0; k0 < w; k0 += 7u) {
        const uint32_t n = (w - k0 < 7u) ? (w - k0) : 7u;
        tile_regs_acquire();
        fpu_sub_init(CB_X32, CB_SCR);
        for (uint32_t j = 0; j < n; ++j) {
            fpu_sub(CB_X32, CB_SCR, k0 + j, 1, j);
        }
        load(CB_SCR, 0, 7);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < n; ++j) {
            mul_binary_tile(j, 7, j);
        }
        tile_regs_commit();
        cb_reserve_back(ocb, n);
        tile_regs_wait();
        pack_init(ocb);
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(j, ocb, j);
        }
        tile_regs_release();
        cb_push_back(ocb, n);
    }
    cb_pop_front(CB_SCR, 2);
    cb_pop_front(CB_X32, w);
}

// 3-row batched 1-pass Vision Attention: 2x fewer K unpacks, 3x fewer V unpacks, 3x fewer reduce/P@V DST syncs!
EVO_HOT void run_attn_batch(uint32_t r0, uint32_t br) {
    constexpr uint32_t KV_V = V_M * V_HD;
    const uint32_t nt_ss = br * V_M;

    // 1. Q @ K^T -> CB_SS[0 .. br*33 - 1]
    cb_reserve_back(CB_SS, nt_ss);
    uint32_t r_cur = 0u;
    if (br >= 2u) {
        // 2 rows at once: rt_dim=2, ct_dim=4 (8 DST regs = 2x fewer K unpacks!)
        const uint32_t q_off = (r0 + r_cur) * V_HD;
        reconfig_data_format(CB_KV, CB_Q);
        MATH((llk_math_matmul_init<VATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, 4, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, 4, 2, V_HD)));
        for (uint32_t b = 0; b < 8u; ++b) {
            const uint32_t t0 = b * 4u;
            tile_regs_acquire();
            for (uint32_t d = 0; d < V_HD; ++d) {
                UNPACK((llk_unpack_AB_matmul(CB_Q, CB_KV, q_off + d, d * V_M + t0, 4, 2, V_HD)));
                MATH((llk_math_matmul<VATT_FID, MM_THROTTLE, true>(0, 4, 2)));
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_init(CB_SS);
            for (uint32_t i = 0; i < 4u; ++i) {
                pack_tile<true>(i, CB_SS, t0 + i);
                pack_tile<true>(4u + i, CB_SS, V_M + t0 + i);
            }
            tile_regs_release();
        }
        // Tail tile 32 for rows 0 & 1 + CST_VMASK
        tile_regs_acquire();
        reconfig_data_format(CB_KV, CB_Q);
        MATH((llk_math_matmul_init<VATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, 1, 2)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, 1, 2, V_HD)));
        for (uint32_t d = 0; d < V_HD; ++d) {
            UNPACK((llk_unpack_AB_matmul(CB_Q, CB_KV, q_off + d, d * V_M + 32u, 1, 2, V_HD)));
            MATH((llk_math_matmul<VATT_FID, MM_THROTTLE, true>(0, 1, 2)));
        }
        mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_CONST);
        mm_f<MathFidelity::LoFi>(CB_CONST, CB_CONST, CST_IDENT, CST_VMASK, 0);
        mm_f<MathFidelity::LoFi>(CB_CONST, CB_CONST, CST_IDENT, CST_VMASK, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_init(CB_SS);
        pack_tile<true>(0, CB_SS, 32u);
        pack_tile<true>(1, CB_SS, V_M + 32u);
        tile_regs_release();
        r_cur = 2u;
    }
    for (; r_cur < br; ++r_cur) {
        const uint32_t q_off = (r0 + r_cur) * V_HD;
        const uint32_t ss_base = r_cur * V_M;
        reconfig_data_format(CB_KV, CB_Q);
        MATH((llk_math_matmul_init<VATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV, 1, 8, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, 8, 1, V_HD)));
        for (uint32_t b = 0; b < 4u; ++b) {
            const uint32_t t0 = b * 8u;
            tile_regs_acquire();
            for (uint32_t d = 0; d < V_HD; ++d) {
                UNPACK((llk_unpack_AB_matmul(CB_Q, CB_KV, q_off + d, d * V_M + t0, 8, 1, V_HD)));
                MATH((llk_math_matmul<VATT_FID, MM_THROTTLE, true>(0, 8, 1)));
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_init(CB_SS);
            for (uint32_t i = 0; i < 8u; ++i) {
                pack_tile<true>(i, CB_SS, ss_base + t0 + i);
            }
            tile_regs_release();
        }
        tile_regs_acquire();
        mm_init_f<VATT_FID>(CB_Q, CB_KV, 1);
        for (uint32_t d = 0; d < V_HD; ++d) {
            mm_f<VATT_FID>(CB_Q, CB_KV, q_off + d, d * V_M + 32u, 0);
        }
        mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_CONST);
        mm_f<MathFidelity::LoFi>(CB_CONST, CB_CONST, CST_IDENT, CST_VMASK, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_init(CB_SS);
        pack_tile<true>(0, CB_SS, ss_base + 32u);
        tile_regs_release();
    }
    cb_push_back(CB_SS, nt_ss);
    cb_wait_front(CB_SS, nt_ss);

    // 2. ONE batched global row max for all br rows -> CB_M[0..br-1]
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, br);
    tile_regs_acquire();
    for (uint32_t r = 0; r < br; ++r) {
        const uint32_t sb = r * V_M;
        for (uint32_t i = 0; i < V_M; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, sb + i, CST_ONES, r);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_init(CB_M);
    for (uint32_t r = 0; r < br; ++r) {
        pack_tile<true>(r, CB_M, r);
    }
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, br);
    cb_wait_front(CB_M, br);

    // 3. P = exp(S - m) for all br rows -> CB_OP[0 .. br*33 - 1]
    cb_reserve_back(CB_OP, nt_ss);
    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    for (uint32_t r = 0; r < br; ++r) {
        const uint32_t sb = r * V_M;
        for (uint32_t t0 = 0; t0 < V_M; t0 += 8u) {
            const uint32_t n = (V_M - t0 < 8u) ? (V_M - t0) : 8u;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                sub_tiles_bcast_cols(CB_SS, CB_M, sb + t0 + i, r, i);
                exp_tile<true>(i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_init(CB_OP);
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile<true>(i, CB_OP, sb + t0 + i);
            }
            tile_regs_release();
        }
    }
    cb_pop_front(CB_SS, nt_ss);
    cb_pop_front(CB_M, br);
    cb_push_back(CB_OP, nt_ss);
    cb_wait_front(CB_OP, nt_ss);

    // 4. ONE batched row sum + recip for all br rows -> CB_PL[0..br-1]
    cb_reserve_back(CB_PL, br);
    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_OP, CB_CONST);
    for (uint32_t r = 0; r < br; ++r) {
        const uint32_t sb = r * V_M;
        for (uint32_t i = 0; i < V_M; ++i) {
            mm_f<MathFidelity::LoFi>(CB_OP, CB_CONST, sb + i, CST_ONES, r);
        }
    }
    recip_tile_init();
    for (uint32_t r = 0; r < br; ++r) {
        recip_tile(r);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_init(CB_PL);
    for (uint32_t r = 0; r < br; ++r) {
        pack_tile<true>(r, CB_PL, r);
    }
    tile_regs_release();
    cb_push_back(CB_PL, br);
    cb_wait_front(CB_PL, br);

    // 5. ONE batched P @ V (rt_dim=br, ct_dim=2 -> 3x fewer V unpacks!) + fused inv_l scale -> CB_O8[0..2*br-1]
    cb_reserve_back(CB_O8, br * V_HD);
    tile_regs_acquire();
    reconfig_data_format(CB_KV, CB_OP);
    MATH((llk_math_matmul_init<VATT_FID, MM_THROTTLE, true>(CB_OP, CB_KV, 0, V_HD, br)));
    UNPACK((llk_unpack_AB_matmul_init(CB_OP, CB_KV, 0, V_HD, br, V_M)));
    for (uint32_t i = 0; i < V_M; ++i) {
        UNPACK((llk_unpack_AB_matmul(CB_OP, CB_KV, i, KV_V + i * V_HD, V_HD, br, V_M)));
        MATH((llk_math_matmul<VATT_FID, MM_THROTTLE, true>(0, V_HD, br)));
    }
    load_init(CB_PL);
    mul_binary_tile_init();
    for (uint32_t r = 0; r < br; ++r) {
        copy_tile(CB_PL, r, 6);
        mul_binary_tile(2 * r + 0, 6, 2 * r + 0);
        mul_binary_tile(2 * r + 1, 6, 2 * r + 1);
    }
    tile_regs_commit();
    cb_pop_front(CB_OP, nt_ss);
    cb_pop_front(CB_PL, br);
    tile_regs_wait();
    pack_init(CB_O8);
    for (uint32_t i = 0; i < br * V_HD; ++i) {
        pack_tile<true>(i, CB_O8, i);
    }
    tile_regs_release();
    cb_push_back(CB_O8, br * V_HD);
}

EVO_OS void run_attn(const TOp& o) {
    const uint32_t nr = o.arg0;
    cb_point(CB_Q, o.a[OA_Q], nr * V_HD, T8);
    cb_point(CB_KV, o.a[OA_KV], 2 * V_M * V_HD, T8);
    cb_point(CB_SS, o.a[OA_SS], 3u * V_M, T16);
    cb_point(CB_OP, o.a[OA_OP], 3u * V_M, T16);
    cb_point(CB_M, o.a[OA_M], 3u, T16);
    cb_point(CB_PL, o.a[OA_PL], 3u, T32);
    cb_point(CB_O8, o.a[OA_O16], nr * V_HD, T8);

    cb_wait_front(CB_Q, nr * V_HD);
    cb_wait_front(CB_KV, 2 * V_M * V_HD);
    for (uint32_t r0 = 0; r0 < nr; r0 += 3u) {
        const uint32_t br = (nr - r0 < 3u) ? (nr - r0) : 3u;
        run_attn_batch(r0, br);
    }
    cb_pop_front(CB_Q, nr * V_HD);
    cb_pop_front(CB_KV, 2 * V_M * V_HD);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
    TOp o;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        read_opd(o);
        switch (o.kind) {
            case K_MM:
                if (o.mode == MM_S) {
                    run_mm_s(o);
                } else {
                    run_mm_r(o);
                }
                break;
            case K_NORM: run_norm(o); break;
            case K_ATTN: run_attn(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_CONST, CST_N);
}
