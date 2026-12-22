// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (EVO_VISION) TRISC: 24L InternViT-300M (1025 tokens, hidden=1024) + Projector (4096->896->896).
// FP32 DST accumulation (8 tiles), HiFi3 matmuls & 5-chunk flash attention (masking padded cols 1025..1055),
// exact fp32 erf GELU.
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

constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
constexpr uint32_t EPS_V = get_compile_time_arg_val(CT_EPS_V);
constexpr uint32_t EPS_P = get_compile_time_arg_val(CT_EPS_P);

#ifdef EVO_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(EVO_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi3;
#endif
#ifdef EVO_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(EVO_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi3;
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
ALWI void fpu_sub_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWSUB, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_sub(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWSUB, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}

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
EVO_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
EVO_NOINL void fexp(uint32_t a) {
    exp_tile_init<true>();
    exp_tile<true>(a);
}
ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::evo_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, evo_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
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

EVO_NOINL void mm_k(uint32_t wcb, uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0) {
    reconfig_data_format(wcb, CB_IN0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, wcb, 0, 2, rp)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, wcb, 0, 2, rp, kt)));
    const uint32_t pt = 2 * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(CB_IN0, rp * pc * (q + 1));
        }
        cb_wait_front(wcb, pt);
        for (uint32_t k = 0; k < pc; ++k) {
            UNPACK((llk_unpack_AB_matmul(CB_IN0, wcb, q * pc + k, 2 * k, 2, rp, kt)));
            MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, 2, rp)));
        }
        cb_pop_front(wcb, pt);
    }
}

struct TOp {
    uint32_t kind, what, rpb, kt, piece, np, p0, epi, wbf16, w_slots, arg0;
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

EVO_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t n16 = (o.epi == E_RES) ? 0 : ((o.epi == E_POS) ? 2 * rp : 2);
    const uint32_t n32 = (o.epi == E_RES_BIAS || o.epi == E_RES) ? 2 * rp : 0;
    const bool is16 = (o.what == W_VQKV || o.what == W_VFC1 || o.what == W_PROJ1 || o.what == W_PROJ2);
    const uint32_t ocb = is16 ? CB_O16 : CB_O32;

    cb_point(CB_IN0, o.a[OA_IN0], nq * rp * pc, T16);
    cb_point(wcb, o.a[OA_W], o.w_slots * 2 * pc, o.wbf16 ? T16 : T8);
    if (n16) {
        cb_point(CB_S16, o.a[OA_S16], 16, T16);
    }
    if (n32) {
        cb_point(CB_S32, o.a[OA_S32], 4 * rp, T32);
    }
    cb_point(ocb, o.a[is16 ? OA_O16 : OA_O32], 4 * rp, is16 ? T16 : T32);

    for (uint32_t s = 0; s < o.np; ++s) {
        if (n16) {
            cb_wait_front(CB_S16, n16);
        }
        if (n32) {
            cb_wait_front(CB_S32, n32);
        }
        tile_regs_acquire();
        if (o.epi == E_POS) {
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                load(CB_S16, i, i);
            }
        } else if (o.epi == E_BIAS || o.epi == E_BIAS_GELU) {
            for (uint32_t r = 0; r < rp; ++r) {
                load(CB_S16, 0, 2 * r);
                load(CB_S16, 1, 2 * r + 1);
            }
        } else if (o.epi == E_RES_BIAS || o.epi == E_RES) {
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                load(CB_S32, i, i);
            }
        }
        mm_k(wcb, rp, kt, pc, nq, s == 0);
        if (o.epi == E_RES_BIAS) {
            mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 0, 2 * r);
                mm_f<MathFidelity::HiFi4>(CB_CONST, CB_S16, CST_IDENT, 1, 2 * r + 1);
            }
        } else if (o.epi == E_BIAS_GELU) {
            fast_gelu_init();
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                fast_gelu(i);
            }
        }
        tile_regs_commit();
        if (n16) {
            cb_pop_front(CB_S16, n16);
        }
        if (n32) {
            cb_pop_front(CB_S32, n32);
        }
        cb_reserve_back(ocb, 2 * rp);
        tile_regs_wait();
        for (uint32_t i = 0; i < 2 * rp; ++i) {
            pack_to(i, ocb, i);
        }
        tile_regs_release();
        cb_push_back(ocb, 2 * rp);
    }
    cb_pop_front(CB_IN0, rp * kt);
}

EVO_HOT void run_norm(const TOp& o) {
    const uint32_t ncg = o.arg0;
    const bool is_proj = (o.what == W_PROJ_LN);
    // Exact powers-of-two reciprocals:
    //   Vision (D=1024):   1/1024 = 2^-10 (0x3A800000), 1/(1024*32) = 2^-15 (0x38000000)
    //   Projector (D=4096): 1/4096 = 2^-12 (0x39800000), 1/(4096*32) = 2^-17 (0x37000000)
    const uint32_t inv_n = is_proj ? 0x39800000u : 0x3A800000u;
    const uint32_t inv_n32 = is_proj ? 0x37000000u : 0x38000000u;
    const uint32_t eps_bits = is_proj ? EPS_P : EPS_V;

    cb_point(CB_X32, o.a[OA_X32], 16, T32);
    cb_point(CB_O16, o.a[OA_O16], 16, T16);
    cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    cb_point(CB_R, o.a[OA_R], 2 * ncg, T32);
    cb_point(CB_O32, o.a[OA_O32], 2, T32);

    cb_wait_front(CB_X32, 16);
    tile_regs_acquire();
    mul_acc_init(CB_X32, CB_X32);
    for (uint32_t k = 0; k < 16; ++k) {
        mul_acc(CB_X32, CB_X32, k, k, 0);
    }
    mm_init_f<MathFidelity::HiFi4>(CB_X32, CB_CONST);
    for (uint32_t k = 0; k < 16; ++k) {
        mm_f<MathFidelity::HiFi4>(CB_X32, CB_CONST, k, CST_ONES, 1);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 2);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    pack_to(1, CB_O32, 1);
    tile_regs_release();
    cb_push_back(CB_O32, 2);

    cb_wait_front(CB_R, 2 * ncg);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_R, CB_CONST);
    for (uint32_t g = 0; g < ncg; ++g) {
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, 2 * g, CST_ONES, 0);
        mm_f<MathFidelity::HiFi4>(CB_R, CB_CONST, 2 * g + 1, CST_ONES, 1);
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
    cb_pop_front(CB_R, 2 * ncg);
    cb_reserve_back(CB_SCR, 2);
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    pack_to(1, CB_SCR, 1);
    tile_regs_release();
    cb_push_back(CB_SCR, 2);
    cb_wait_front(CB_SCR, 2);

    for (uint32_t k0 = 0; k0 < 16; k0 += 4) {
        tile_regs_acquire();
        fpu_sub_init(CB_X32, CB_SCR);
        for (uint32_t j = 0; j < 4; ++j) {
            fpu_sub(CB_X32, CB_SCR, k0 + j, 1, j);
        }
        load(CB_SCR, 0, 6);
        mul_binary_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            mul_binary_tile(j, 6, j);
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
    cb_pop_front(CB_SCR, 2);
    cb_pop_front(CB_X32, 16);
}

EVO_HOT void flash_part(uint32_t q_off, uint32_t t0, uint32_t n, uint32_t ss_addr, bool mask_last) {
    constexpr uint32_t KV_V = V_M * V_HD;
    cb_point(CB_SS, ss_addr, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_KV, q_off + d, (t0 + i) * V_HD + d, i);
        }
    }
    if (mask_last) {
        // Key tile 32: col 0 = CLS (0.0), cols 1..31 = padded (-1e4)
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_CONST);
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_CONST, CST_IDENT, CST_VMASK, n - 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_to(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);

    reconfig_data_format(CB_CONST, CB_M);
    mul_bcast_cols_init(CB_CONST, CB_M);
    cb_reserve_back(CB_PM, 1);
    tile_regs_acquire();
    mul_tiles_bcast_cols(CB_CONST, CB_M, CST_ONES, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PM, 0);
    tile_regs_release();
    cb_push_back(CB_PM, 1);

    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        exp_tile<true>(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_reserve_back(CB_SS, n);
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_to(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);
    cb_pop_front(CB_M, 1);

    cb_reserve_back(CB_PL, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_PL, 0);
    tile_regs_release();
    cb_push_back(CB_PL, 1);

    cb_reserve_back(CB_OP, V_HD);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SS, CB_KV);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            mm_f<ATT_FID>(CB_SS, CB_KV, i, KV_V + (t0 + i) * V_HD + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < V_HD; ++d) {
        pack_to(d, CB_OP, d);
    }
    tile_regs_release();
    cb_push_back(CB_OP, V_HD);
    cb_pop_front(CB_SS, n);
}

EVO_HOT void merge_5() {
    constexpr uint32_t NP = 5;
    cb_wait_front(CB_OP, NP * V_HD);
    cb_wait_front(CB_PM, NP);
    cb_wait_front(CB_PL, NP);
    cb_reserve_back(CB_D, NP);
    tile_regs_acquire();
    load(CB_PM, 0, 0);
    for (uint32_t i = 1; i < NP; ++i) {
        load(CB_PM, i, 1);
        fmax(0, 1, 0);
    }
    for (uint32_t i = 0; i < NP; ++i) {
        load(CB_PM, i, 1 + i);
        fsub(1 + i, 0, 1 + i);
        fexp(1 + i);
    }
    load(CB_PL, 0, 0);
    fmul(0, 1, 0);
    for (uint32_t i = 1; i < NP; ++i) {
        load(CB_PL, i, 7);
        fmul(7, 1 + i, 7);
        fadd(0, 7, 0);
    }
    frecip(0);
    for (uint32_t i = 0; i < NP; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    load(CB_CONST, CST_IDENT, 0);
    for (uint32_t i = 0; i < NP; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < NP; ++i) {
        pack_to(1 + i, CB_D, i);
    }
    tile_regs_release();
    cb_push_back(CB_D, NP);
    cb_wait_front(CB_D, NP);

    cb_reserve_back(CB_O16, V_HD);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_D, CB_OP);
    for (uint32_t i = 0; i < NP; ++i) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            mm_f<MathFidelity::HiFi4>(CB_D, CB_OP, i, i * V_HD + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < V_HD; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, V_HD);
    cb_pop_front(CB_D, NP);
    cb_pop_front(CB_OP, NP * V_HD);
    cb_pop_front(CB_PM, NP);
    cb_pop_front(CB_PL, NP);
}

EVO_OS void run_attn(const TOp& o) {
    const uint32_t nr = o.arg0;
    cb_point(CB_Q, o.a[OA_Q], nr * V_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * V_M * V_HD, T16);
    cb_point(CB_SS, o.a[OA_SS], 7, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_OP, o.a[OA_OP], 2 * 5 * V_HD, T16);
    cb_point(CB_PM, o.a[OA_PM], 2 * 5, T16);
    cb_point(CB_PL, o.a[OA_PL], 2 * 5, T32);
    cb_point(CB_D, o.a[OA_D], 5, T32);
    cb_point(CB_O16, o.a[OA_O16], 2 * V_HD, T16);

    cb_wait_front(CB_Q, nr * V_HD);
    cb_wait_front(CB_KV, 2 * V_M * V_HD);
    constexpr uint32_t T0[5] = {0, 7, 14, 21, 27};
    constexpr uint32_t CN[5] = {7, 7, 7, 6, 6};
    for (uint32_t rr = 0; rr < nr; ++rr) {
        for (uint32_t c = 0; c < 5; ++c) {
            flash_part(rr * V_HD, T0[c], CN[c], o.a[OA_SS], c == 4);
        }
        merge_5();
    }
    cb_pop_front(CB_Q, nr * V_HD);
    cb_pop_front(CB_KV, 2 * V_M * V_HD);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
    TOp o;
    for (uint32_t cam = 0; cam < NUM_CAMS; ++cam) {
        for (uint32_t op = 0; op < N_OPS_CAM; ++op) {
            read_opd(o);
            switch (o.kind) {
                case K_MM: run_mm(o); break;
                case K_NORM: run_norm(o); break;
                case K_ATTN: run_attn(o); break;
                default: break;
            }
        }
    }
    cb_pop_front(CB_CONST, CST_N);
}
