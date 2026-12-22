// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3E_PREFIX) TRISC:
//   - Token embedding bf16 -> fp32
//   - 28L Nemotron-3 Understanding: RMSNorm, bfp8 QKV / O(+res) / UP(ReLU^2) / DOWN(+res),
//     dual QK-RoPE (unnormalized Q/K_und + k_norm_und_for_gen K_all), single-chunk GQA 2:1 FlashAttn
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
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "cp_defs.hpp"

using namespace c3e;
using namespace cp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t RMS_EPS_BITS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D = get_compile_time_arg_val(CT_INV_D);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);

#ifdef C3E_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(C3E_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef C3E_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(C3E_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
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
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, false)));
}
ALWI void fpu_mul_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_mul(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}

C3_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
C3_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
C3_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
C3_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
C3_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
C3_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
C3_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

template <uint32_t CT>
C3_NOINL void mm_k(uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, CB_W8, 0, CT, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, CT, 1, kt)));
    const uint32_t pt = CT * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(CB_IN0, pc * (q + 1));
        }
        cb_wait_front(CB_W8, pt);
        for (uint32_t k = 0; k < pc; ++k) {
            UNPACK((llk_unpack_AB_matmul(CB_IN0, CB_W8, q * pc + k, CT * k, CT, 1, kt)));
            MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, CT, 1)));
        }
        cb_pop_front(CB_W8, pt);
    }
}

struct TOp {
    uint32_t kind, what, layer, kt, piece, np, p0, epi, res, ct, w_slots, nitems;
    uint32_t a[OA_N];
};

C3_OS void read_opd(TOp& o) {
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

C3_OS void run_mm(const TOp& o) {
    const uint32_t kt = o.kt, pc = o.piece, nq = kt / pc, ct = o.ct;
    const bool is32 = (o.res != 0);
    const uint32_t ocb = is32 ? CB_O32 : CB_O16;
    cb_point(CB_IN0, o.a[OA_IN0], nq * pc, T16);
    cb_point(CB_W8, o.a[OA_W], o.w_slots * ct * pc, T8);
    if (is32) {
        cb_point(CB_S32, o.a[OA_S32], 8, T32);
        cb_point(CB_O32, o.a[OA_O32], 2 * ct, T32);
        cb_wait_front(CB_S32, ct * o.np);
    } else {
        cb_point(CB_O16, o.a[OA_O16], 2 * ct, T16);
    }

    for (uint32_t s = 0; s < o.np; ++s) {
        tile_regs_acquire();
        if (is32) {
            for (uint32_t t = 0; t < ct; ++t) {
                load(CB_S32, ct * s + t, t);
            }
        }
        if (ct == 4) {
            mm_k<4>(kt, pc, nq, s == 0);
        } else {
            mm_k<2>(kt, pc, nq, s == 0);
        }
        if (o.epi == E_RELU2) {
            load(CB_CONST, CST_ZERO, 7);
            for (uint32_t t = 0; t < ct; ++t) {
                fmax(t, 7, t);
                fmul(t, t, t);
            }
        }
        tile_regs_commit();
        cb_reserve_back(ocb, ct);
        tile_regs_wait();
        for (uint32_t t = 0; t < ct; ++t) {
            pack_to(t, ocb, t);
        }
        tile_regs_release();
        cb_push_back(ocb, ct);
    }
    cb_pop_front(CB_IN0, kt);
    if (is32) {
        cb_pop_front(CB_S32, ct * o.np);
    }
}

C3_HOT void run_norm(const TOp& o) {
    cb_point(CB_X32, o.a[OA_X32], NORM_K, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], NCG, T32);
    cb_point(CB_STAT, o.a[OA_D], 1, T32);
    cb_point(CB_O16, o.a[OA_O16], NORM_K, T16);

    cb_wait_front(CB_X32, NORM_K);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < NORM_K; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_STAT, 1);
    tile_regs_wait();
    pack_to(0, CB_STAT, 0);
    tile_regs_release();
    cb_push_back(CB_STAT, 1);

    cb_wait_front(CB_R, NCG);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < NCG; ++g) {
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, g, CST_ONES, 0);
    }
    fscale(0, INV_D);
    binop_with_scalar_tile_init();
    add_unary_tile(0, RMS_EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(CB_R, NCG);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_wait_front(CB_SCR, 1);

    for (uint32_t k0 = 0; k0 < NORM_K; k0 += 4) {
        tile_regs_acquire();
        fpu_mul_init(CB_X32, CB_SCR);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_mul(CB_X32, CB_SCR, k0 + j, 0, j);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O16, 4);
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            pack_to(j, CB_O16, j);
        }
        tile_regs_release();
        cb_push_back(CB_O16, 4);
    }
    cb_pop_front(CB_SCR, 1);
    cb_pop_front(CB_X32, NORM_K);
}

C3_HOT void apply_split_rope_pair(uint32_t d) {
    // Expects xa in DST[0], xb in DST[1]; uses DST[6], DST[7]; cos in CB_S16[4..7], sin_signed in CB_S16[8..11]
    load(CB_S16, 8 + d, 6);       // sin0 (-sin)
    fmul(1, 6, 6);                // xb * sin0
    load(CB_S16, 4 + d + 2, 7);   // cos1
    fmul(1, 7, 1);                // xb * cos1
    load(CB_S16, 8 + d + 2, 7);   // sin1 (+sin)
    fmul(0, 7, 7);                // xa * sin1
    fadd(1, 7, 1);                // out1
    load(CB_S16, 4 + d, 7);       // cos0
    fmul(0, 7, 0);                // xa * cos0
    fadd(0, 6, 0);                // out0
}

C3_HOT void run_qk_rope(const TOp& o, uint32_t lin) {
    cb_point(CB_Q, o.a[OA_Q], HD_T, T16);
    cb_point(CB_S16, o.a[OA_S16], 3 * HD_T, T16);
    cb_point(CB_D, o.a[OA_D], 2, T32);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_O16, o.a[OA_O16], 4, T16);

    for (uint32_t w = 0; w < o.nitems; ++w) {
        const uint32_t it = lin + w * NCORES;
        const uint32_t hs = it % (H_Q + H_KV);
        const bool is_q = (hs < H_Q);

        cb_wait_front(CB_Q, HD_T);
        cb_wait_front(CB_S16, 3 * HD_T);

        // Pass A (Q_und or K_und): NO QK norm, direct Split-Half RoPE!
        for (uint32_t d = 0; d < 2; ++d) {
            tile_regs_acquire();
            load(CB_Q, d, 0);
            load(CB_Q, d + 2, 1);
            apply_split_rope_pair(d);
            tile_regs_commit();
            cb_reserve_back(CB_O16, 2);
            tile_regs_wait();
            pack_to(0, CB_O16, 0);
            pack_to(1, CB_O16, 1);
            tile_regs_release();
            cb_push_back(CB_O16, 2);
        }

        // Pass B (K only): k_norm_und_for_gen (RMSNorm(128) * w) + Split-Half RoPE -> K_ALL[layer]!
        if (!is_q) {
            tile_regs_acquire();
            mul_acc_init(CB_Q, CB_Q);
            for (uint32_t d = 0; d < HD_T; ++d) {
                mul_acc(CB_Q, CB_Q, d, d, 0);
            }
            tile_regs_commit();
            cb_reserve_back(CB_D, 1);
            tile_regs_wait();
            pack_to(0, CB_D, 0);
            tile_regs_release();
            cb_push_back(CB_D, 1);
            cb_wait_front(CB_D, 1);

            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_D, CB_CONST);
            mm_f<MathFidelity::HiFi4>(CB_D, CB_CONST, 0, CST_ONES, 0);
            fscale(0, INV_HD);
            binop_with_scalar_tile_init();
            add_unary_tile(0, RMS_EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            cb_pop_front(CB_D, 1);
            cb_reserve_back(CB_SCR, 1);
            tile_regs_wait();
            pack_to(0, CB_SCR, 0);
            tile_regs_release();
            cb_push_back(CB_SCR, 1);
            cb_wait_front(CB_SCR, 1);

            for (uint32_t d = 0; d < 2; ++d) {
                tile_regs_acquire();
                fpu_mul_init(CB_Q, CB_SCR);
                fpu_mul(CB_Q, CB_SCR, d, 0, 0);
                fpu_mul(CB_Q, CB_SCR, d + 2, 0, 1);
                load(CB_S16, d, 6);
                fmul(0, 6, 0);
                load(CB_S16, d + 2, 6);
                fmul(1, 6, 1);
                apply_split_rope_pair(d);
                tile_regs_commit();
                cb_reserve_back(CB_O16, 2);
                tile_regs_wait();
                pack_to(0, CB_O16, 0);
                pack_to(1, CB_O16, 1);
                tile_regs_release();
                cb_push_back(CB_O16, 2);
            }
            cb_pop_front(CB_SCR, 1);
        }

        cb_pop_front(CB_Q, HD_T);
        cb_pop_front(CB_S16, 3 * HD_T);
    }
}

// Exact single-chunk causal attention for PT <= 8 (zero merge_parts!)
C3_HOT void run_attn(const TOp& o) {
    constexpr uint32_t KV_V = PT * HD_T;
    cb_point(CB_Q, o.a[OA_Q], GQA * HD_T, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * PT * HD_T, T16);
    cb_point(CB_MSK, o.a[OA_MSK], PT, T16);
    cb_point(CB_SS, o.a[OA_SS], PT, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 2, T32);
    cb_point(CB_OP, o.a[OA_OP], HD_T, T16);
    cb_point(CB_O16, o.a[OA_O16], GQA * HD_T, T16);

    cb_wait_front(CB_Q, GQA * HD_T);
    cb_wait_front(CB_KV, 2 * PT * HD_T);
    cb_wait_front(CB_MSK, PT);

    for (uint32_t hh = 0; hh < GQA; ++hh) {
        const uint32_t q_off = hh * HD_T;

        // 1. S[0..PT-1] = Q @ K^T + mask_2d
        cb_reserve_back(CB_SS, PT);
        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
        for (uint32_t i = 0; i < PT; ++i) {
            for (uint32_t d = 0; d < HD_T; ++d) {
                mm_f<ATT_FID>(CB_Q, CB_KV, q_off + d, i * HD_T + d, i);
            }
        }
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK);
        for (uint32_t i = 0; i < PT; ++i) {
            mm_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK, CST_IDENT, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < PT; ++i) {
            pack_to(i, CB_SS, i);
        }
        tile_regs_release();
        cb_push_back(CB_SS, PT);
        cb_wait_front(CB_SS, PT);

        // 2. m = row_max(S)
        reconfig_data_format(CB_SS, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
        cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        for (uint32_t i = 0; i < PT; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_M, 0);
        tile_regs_release();
        reduce_uninit(CB_SS);
        cb_push_back(CB_M, 1);
        cb_wait_front(CB_M, 1);

        // 3. P = exp(S - m)
        reconfig_data_format(CB_SS, CB_M);
        sub_bcast_cols_init(CB_SS, CB_M);
        exp_tile_init<false>();
        tile_regs_acquire();
        for (uint32_t i = 0; i < PT; ++i) {
            sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
            exp_tile<false>(i);
        }
        tile_regs_commit();
        cb_pop_front(CB_SS, PT);
        cb_reserve_back(CB_SS, PT);
        tile_regs_wait();
        for (uint32_t i = 0; i < PT; ++i) {
            pack_to(i, CB_SS, i);
        }
        tile_regs_release();
        cb_push_back(CB_SS, PT);
        cb_wait_front(CB_SS, PT);
        cb_pop_front(CB_M, 1);

        // 4. l = row_sum(P) -> CB_PL[0] (fp32, broadcast across all 32 cols!)
        cb_reserve_back(CB_PL, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
        for (uint32_t i = 0; i < PT; ++i) {
            mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CST_ONES, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_PL, 0);
        tile_regs_release();
        cb_push_back(CB_PL, 1);

        // 5. O_raw = P @ V -> CB_OP[0..3]
        cb_reserve_back(CB_OP, HD_T);
        tile_regs_acquire();
        mm_init_f<ATT_FID>(CB_SS, CB_KV);
        for (uint32_t i = 0; i < PT; ++i) {
            for (uint32_t d = 0; d < HD_T; ++d) {
                mm_f<ATT_FID>(CB_SS, CB_KV, i, KV_V + i * HD_T + d, d);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < HD_T; ++d) {
            pack_to(d, CB_OP, d);
        }
        tile_regs_release();
        cb_push_back(CB_OP, HD_T);
        cb_pop_front(CB_SS, PT);

        // 6. O = O_raw * recip(l) -> CB_O16[0..3]
        cb_wait_front(CB_OP, HD_T);
        cb_wait_front(CB_PL, 1);
        tile_regs_acquire();
        load(CB_PL, 0, 4);
        frecip(4);
        for (uint32_t d = 0; d < HD_T; ++d) {
            load(CB_OP, d, d);
            fmul(d, 4, d);
        }
        tile_regs_commit();
        cb_pop_front(CB_OP, HD_T);
        cb_pop_front(CB_PL, 1);
        cb_reserve_back(CB_O16, HD_T);
        tile_regs_wait();
        for (uint32_t d = 0; d < HD_T; ++d) {
            pack_to(d, CB_O16, d);
        }
        tile_regs_release();
        cb_push_back(CB_O16, HD_T);
    }

    cb_pop_front(CB_Q, GQA * HD_T);
    cb_pop_front(CB_KV, 2 * PT * HD_T);
    cb_pop_front(CB_MSK, PT);
}

C3_OS void run_embed(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], NORM_K, T16);
    cb_point(CB_O32, o.a[OA_O32], NORM_K, T32);
    cb_wait_front(CB_S16, NORM_K);
    for (uint32_t t0 = 0; t0 < NORM_K; t0 += 4) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            load(CB_S16, t0 + j, j);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O32, 4);
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) {
            pack_to(j, CB_O32, j);
        }
        tile_regs_release();
        cb_push_back(CB_O32, 4);
    }
    cb_pop_front(CB_S16, NORM_K);
}

}  // namespace

void kernel_main() {
    const uint32_t lin = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
    TOp o;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        read_opd(o);
        switch (o.kind) {
            case K_MM: run_mm(o); break;
            case K_NORM: run_norm(o); break;
            case K_QK_ROPE: run_qk_rope(o, lin); break;
            case K_ATTN: run_attn(o); break;
            case K_EMBED: run_embed(o); break;
            default: break;
        }
    }
    cb_pop_front(CB_CONST, CST_N);
}
