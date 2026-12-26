// SPDX-License-Identifier: Apache-2.0
//
// LingBot-VA Multi-Chip Tensor-Parallel (TP=2 & TP=4) — TRISC:
//   - Permanent L1 fp32 residual CB_XRES (bit-identical across all chips via canonical chip-order AllReduce!)
//   - 2-phase Hub exact full-width RMSNorm(3072) (local N_RED_TP -> cross-chip 1-packet -> canonical sum -> rsqrt)
//   - Parallel Q+K (0..D_TP-1) & zero-spill V (D_TP..2*D_TP-1) in K_QKV1
//   - Parallel pos||neg Video FlashAttention & 8-way Split-K Action FlashAttention
//   - Row-Parallel K_O1, K_O2, K_FF2 -> local partial -> Fabric AllReduce -> canonical fp32 sum + bias + gate + CB_XRES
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
#include "api/compute/transpose_dest.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "lva_tp_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void lva_gelu_fast() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat t0 = sfpi::dst_reg[0];
        sfpi::vFloat t1 = sfpi::dst_reg[1];
        t0 = sfpi::setsgn(t0, 0);
        t1 = sfpi::setsgn(t1, 0);
        v_if(t0 > 4.25f) { t0 = 4.25f; }
        v_endif;
        v_if(t1 > 4.25f) { t1 = 4.25f; }
        v_endif;
        sfpi::vFloat q0 = t0 * -1.432145018e-05f + 3.306026920e-04f;
        sfpi::vFloat q1 = t1 * -1.432145018e-05f + 3.306026920e-04f;
        q0 = q0 * t0 + -3.156597493e-03f;
        q1 = q1 * t1 + -3.156597493e-03f;
        q0 = q0 * t0 + 1.561119035e-02f;
        q1 = q1 * t1 + 1.561119035e-02f;
        q0 = q0 * t0 + -3.921917826e-02f;
        q1 = q1 * t1 + -3.921917826e-02f;
        q0 = q0 * t0 + 3.103299625e-02f;
        q1 = q1 * t1 + 3.103299625e-02f;
        q0 = q0 * t0 + 4.830191657e-02f;
        q1 = q1 * t1 + 4.830191657e-02f;
        q0 = q0 * t0 + 5.249063484e-03f;
        q1 = q1 * t1 + 5.249063484e-03f;
        q0 = q0 * t0 + -3.992681503e-01f;
        q1 = q1 * t1 + -3.992681503e-01f;
        q0 = q0 * t0 + 4.999349117e-01f;
        q1 = q1 * t1 + 4.999349117e-01f;
        q0 = t0 * q0;
        q1 = t1 * q1;
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = (x0 + sfpi::setsgn(x0, 0)) * 0.5f - q0;
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::dst_reg[1] = (x1 + sfpi::setsgn(x1, 0)) * 0.5f - q1;
        sfpi::dst_reg += 2;
    }
}
inline void lva_gelu_fast_init() {}
}  // namespace ckernel::sfpu
#endif

using namespace lva;
using namespace lvd_tp;

namespace {

constexpr uint32_t EPS_BITS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D_BITS = get_compile_time_arg_val(CT_INV_D);
constexpr uint32_t K_DONE = 255;

#ifdef LVA_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(LVA_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef LVA_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(LVA_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::lva_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, lva_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}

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

template <uint32_t ROWS, bool COL_MAJOR = false>
ALWI void mm_col_init(uint32_t in0, uint32_t wcb, uint32_t kt) {
    reconfig_data_format(wcb, in0);
    const uint32_t kstride = COL_MAJOR ? 1u : kt;
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE, true>(in0, wcb, 0, 1, ROWS)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, 1, ROWS, kstride)));
}
template <uint32_t ROWS, bool COL_MAJOR = false>
LVA_NOINL void mm_col_step(uint32_t in0, uint32_t wcb, uint32_t kt, uint32_t dst_base = 0, uint32_t ta_base = 0) {
    const uint32_t kstride = COL_MAJOR ? 1u : kt;
    UNPACK(({
        for (uint32_t k = 0; k < kt; ++k) {
            const uint32_t ta0 = ta_base + (COL_MAJOR ? (k * ROWS) : k);
            llk_unpack_AB_matmul(in0, wcb, ta0, k, 1, ROWS, kstride);
        }
    }));
    MATH((llk_math_matmul<MM_FID, MM_THROTTLE, true>(dst_base, 1, ROWS, kt)));
}
template <uint32_t ROWS, bool COL_MAJOR = false>
LVA_NOINL void mm_col_acc(uint32_t in0, uint32_t wcb, uint32_t kt, uint32_t dst_base = 0) {
    mm_col_init<ROWS, COL_MAJOR>(in0, wcb, kt);
    mm_col_step<ROWS, COL_MAJOR>(in0, wcb, kt, dst_base);
}

ALWI void add_acc_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::LoFi>(a, b, 1)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void add_acc(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi,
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
LVA_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) { binary_max_tile_init(); binary_max_tile(a, b, o); }
LVA_NOINL void fexp(uint32_t a) { exp_tile_init<true>(); exp_tile<true>(a); }
LVA_NOINL void frecip(uint32_t a) { recip_tile_init(); recip_tile(a); }
LVA_NOINL void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
LVA_NOINL void fadd_scalar(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
LVA_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

FORCE_INLINE uint32_t mod_cst_tile(uint32_t k, uint32_t r, uint32_t is_first) {
    if (!is_first) return CST_E0 + k;
    if constexpr (ACTION_MODE) {
        return CST_EF0 + k;
    } else {
        return ((r % MT_S) == 0) ? (CST_E6 + k) : (CST_E0 + k);
    }
}

struct TOp {
    uint32_t kind, layer, step, arg0, arg1, arg2, arg3;
    uint32_t a[OA_N];
    uint32_t kvb[5];
};

LVA_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_A; ++i) f[i] = read_tile_value(CB_OPD, 0, i);
    if (o.kind != K_NOP && o.kind != K_DONE) {
        for (uint32_t i = 0; i < OA_N; ++i) o.a[i] = read_tile_value(CB_OPD, 0, OD_A + i);
        if (o.kind == K_ATTN1) {
            for (uint32_t i = 0; i < 5; ++i) o.kvb[i] = read_tile_value(CB_OPD, 0, OD_KVB + i);
        }
    }
    cb_pop_front(CB_OPD, 1);
}

// ------------------------------------------------------------------ Compact 1-Tile Reducers & TP Hub Stat
LVA_HOT void run_reduce_l1(const TOp& o) {
    cb_point(CB_S32, o.a[OA_STAT], OWN_PER_RED, T32);
    cb_point(CB_O32, o.a[OA_O32], 1, T32);
    cb_wait_front(CB_S32, OWN_PER_RED);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_S32);
    copy_init(CB_S32);
    copy_tile(CB_S32, 0, 0);
    for (uint32_t k = 1; k < OWN_PER_RED; ++k) {
        copy_init(CB_S32);
        copy_tile(CB_S32, k, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, 1);
    tile_regs_wait();
    pack_to(0, CB_O32, 0);
    tile_regs_release();
    cb_push_back(CB_O32, 1);
    cb_pop_front(CB_S32, OWN_PER_RED);
}

LVA_HOT void run_hub_stat_tp(const TOp& o, uint32_t A) {
    const uint32_t mode = o.arg0;
    const uint32_t stat_slot = o.arg1;
    const uint32_t out_n = (mode == STAT_RMS1) ? MT : (2 * MT);
    cb_point(CB_SUM, o.a[OA_STAT] + HUB_SUM_OFF, 1, T32);

    if (mode == STAT_LN) {
        // Local full-width LayerNorm across all 8 reducers (CB_XRES is already identical across chips!)
        cb_point(CB_S32, o.a[OA_STAT], N_REDUCERS, T32);
        cb_wait_front(CB_S32, N_REDUCERS);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S32);
        copy_init(CB_S32);
        copy_tile(CB_S32, 0, 0);
        for (uint32_t k = 1; k < N_REDUCERS; ++k) {
            copy_init(CB_S32);
            copy_tile(CB_S32, k, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        fscale(0, INV_D_BITS);
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
        tile_regs_commit();
        cb_reserve_back(CB_SUM, 1);
        tile_regs_wait();
        pack_to(0, CB_SUM, 0);
        tile_regs_release();
        cb_push_back(CB_SUM, 1);
        cb_pop_front(CB_S32, N_REDUCERS);
    } else {
        // Exact full-width RMSNorm(3072) across TP chips:
        //   Phase 1: sum local N_RED_TP reducers -> pack into HUB_PEER_STAT_OFF[stat_slot][MY_COORD]
        const uint32_t peer_base = A + HUB_PEER_STAT_OFF + stat_slot * TP_SIZE * T32;
        cb_point(CB_S32, o.a[OA_STAT], N_RED_TP, T32);
        cb_point(CB_O32, peer_base + MY_COORD * T32, 1, T32);
        cb_wait_front(CB_S32, N_RED_TP);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S32);
        copy_init(CB_S32);
        copy_tile(CB_S32, 0, 0);
        for (uint32_t k = 1; k < N_RED_TP; ++k) {
            copy_init(CB_S32);
            copy_tile(CB_S32, k, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        // Pop phase-1 CB_S32 BEFORE pushing CB_O32 so NCRISC cannot race on CB_S32!
        cb_pop_front(CB_S32, N_RED_TP);
        cb_reserve_back(CB_O32, 1);
        tile_regs_wait();
        pack_to(0, CB_O32, 0);
        tile_regs_release();
        cb_push_back(CB_O32, 1);

        //   Phase 2: wait for all TP_SIZE chip partial sums -> canonical chip-order sum -> scale 1/3072 -> P^T!
        cb_point(CB_S32, peer_base, TP_SIZE, T32);
        cb_wait_front(CB_S32, TP_SIZE);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S32);
        copy_init(CB_S32);
        copy_tile(CB_S32, 0, 0);
        for (uint32_t c = 1; c < TP_SIZE; ++c) {
            copy_init(CB_S32);
            copy_tile(CB_S32, c, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        fscale(0, INV_D_BITS);
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
        tile_regs_commit();
        cb_reserve_back(CB_SUM, 1);
        tile_regs_wait();
        pack_to(0, CB_SUM, 0);
        tile_regs_release();
        cb_push_back(CB_SUM, 1);
        cb_pop_front(CB_S32, TP_SIZE);
    }

    cb_wait_front(CB_SUM, 1);
    cb_point(CB_O32, o.a[OA_O32], out_n, T32);
    constexpr uint32_t RBLK = (MT >= 2) ? 2 : 1;
    cb_reserve_back(CB_O32, out_n);

    for (uint32_t r0 = 0; r0 < MT; r0 += RBLK) {
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST);
        for (uint32_t i = 0; i < RBLK; ++i) {
            mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, 0, CST_R0 + 2u * (r0 + i), i);
        }
        if (mode != STAT_RMS1) {
            for (uint32_t i = 0; i < RBLK; ++i) {
                mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, 0, CST_R0 + 2u * (r0 + i) + 1u, RBLK + i);
            }
        }

        if (mode == STAT_LN) {
            load(CB_CONST, CST_ZERO, 6);
            for (uint32_t i = 0; i < RBLK; ++i) {
                fmul(i, i, 2 * RBLK + i);
                fsub(RBLK + i, 2 * RBLK + i, RBLK + i);
                fmax(RBLK + i, 6, RBLK + i);
                fadd_scalar(RBLK + i, EPS_BITS);
            }
            rsqrt_tile_init();
            for (uint32_t i = 0; i < RBLK; ++i) rsqrt_tile(RBLK + i);
        } else {
            for (uint32_t i = 0; i < RBLK; ++i) fadd_scalar(i, EPS_BITS);
            if (mode == STAT_RMS2) {
                for (uint32_t i = 0; i < RBLK; ++i) fadd_scalar(RBLK + i, EPS_BITS);
            }
            rsqrt_tile_init();
            for (uint32_t i = 0; i < RBLK; ++i) rsqrt_tile(i);
            if (mode == STAT_RMS2) {
                for (uint32_t i = 0; i < RBLK; ++i) rsqrt_tile(RBLK + i);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < RBLK; ++i) {
            pack_to(i, CB_O32, r0 + i);
            if (mode != STAT_RMS1) pack_to(RBLK + i, CB_O32, MT + r0 + i);
        }
        tile_regs_release();
    }
    cb_push_back(CB_O32, out_n);
    cb_pop_front(CB_SUM, 1);
}

// ------------------------------------------------------------------ Owner Ops
LVA_OS void run_in(const TOp& o) {
    cb_point(CB_X32, o.a[OA_X32], MT_S * KIN_T, T32);
    cb_point(CB_W16, o.a[OA_W], KIN_T, T16);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O32, o.a[OA_O32], MT, T32);

    cb_wait_front(CB_X32, MT_S * KIN_T);
    cb_wait_front(CB_W16, KIN_T);
    cb_wait_front(CB_S16, 1);
    if (o.arg0) {
        cb_wait_front(CB_XRES, MT);
        cb_pop_front(CB_XRES, MT);
    }

    tile_regs_acquire();
    for (uint32_t r = 0; r < MT_S; ++r) load(CB_S16, 0, r);
    mm_col_acc<MT_S>(CB_X32, CB_W16, KIN_T);
    tile_regs_commit();

    cb_reserve_back(CB_XRES, MT);
    tile_regs_wait();
    for (uint32_t cfg = 0; cfg < B_CFG; ++cfg) {
        for (uint32_t r = 0; r < MT_S; ++r) pack_to(r, CB_XRES, cfg * MT_S + r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, MT);
    cb_pop_front(CB_X32, MT_S * KIN_T);
    cb_pop_front(CB_W16, KIN_T);
    cb_pop_front(CB_S16, 1);

    cb_wait_front(CB_XRES, MT);
    cb_point(CB_SUM, o.a[OA_X32], 2 * MT_S, T32);
    tile_regs_acquire();
    for (uint32_t r = 0; r < MT_S; ++r) {
        load(CB_XRES, r, r);
        fmul(r, r, MT_S + r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_SUM, 2 * MT_S);
    tile_regs_wait();
    for (uint32_t r = 0; r < 2 * MT_S; ++r) pack_to(r, CB_SUM, r);
    tile_regs_release();
    cb_push_back(CB_SUM, 2 * MT_S);
    cb_wait_front(CB_SUM, 2 * MT_S);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST);
    for (uint32_t r = 0; r < MT_S; ++r) {
        mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, r, CST_L0, r);
        mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, MT_S + r, CST_L1, r);
    }
    transpose_dest_init<true, true>();
    for (uint32_t r = 0; r < MT_S; ++r) transpose_dest<true, true>(r);
    tile_regs_commit();
    cb_pop_front(CB_SUM, 2 * MT_S);
    cb_reserve_back(CB_O32, MT);
    tile_regs_wait();
    for (uint32_t cfg = 0; cfg < B_CFG; ++cfg) {
        for (uint32_t r = 0; r < MT_S; ++r) pack_to(r, CB_O32, cfg * MT_S + r);
    }
    tile_regs_release();
    cb_push_back(CB_O32, MT);
}

LVA_OS void run_norm(const TOp& o, uint32_t xloc_base, uint32_t stat_mc_base) {
    const uint32_t sub = o.arg0;
    const uint32_t is_first = o.arg1;
    const bool modulated = (sub != NORM_2_PLAIN);
    const uint32_t k_sh = (sub == NORM_3) ? 3u : 0u;
    const uint32_t k_s1 = k_sh + 1u;

    cb_point(CB_XLOC, xloc_base, MT, T8);
    cb_point(CB_STAT_MC, stat_mc_base, 2 * MT, T32);
    cb_wait_front(CB_XRES, MT);
    cb_wait_front(CB_STAT_MC, 2 * MT);
    if (modulated) {
        cb_point(CB_S16, o.a[OA_S16], 1, T16);
        cb_wait_front(CB_S16, 1);
    }

    cb_reserve_back(CB_XLOC, MT);
    constexpr uint32_t RBLK_N = (MT >= 2) ? 2 : 1;
    for (uint32_t r0 = 0; r0 < MT; r0 += RBLK_N) {
        const uint32_t cs0 = modulated ? mod_cst_tile(k_s1, r0, is_first) : 0u;
        const uint32_t ch0 = modulated ? mod_cst_tile(k_sh, r0, is_first) : 0u;
        const bool same_mod = (RBLK_N == 1) || (!modulated) || (mod_cst_tile(k_s1, r0 + 1u, is_first) == cs0);
        if (same_mod) {
            tile_regs_acquire();
            if (modulated) {
                mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_S16);
                mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, cs0, 0, 6);
                mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, ch0, 0, 7);
            }
            reconfig_data_format_srca(CB_XRES);
            copy_init(CB_XRES);
            for (uint32_t i = 0; i < RBLK_N; ++i) copy_tile(CB_XRES, r0 + i, i);
            copy_init(CB_STAT_MC);
            for (uint32_t i = 0; i < RBLK_N; ++i) {
                copy_tile(CB_STAT_MC, r0 + i, RBLK_N + i);
                copy_tile(CB_STAT_MC, MT + r0 + i, 2 * RBLK_N + i);
            }
            sub_binary_tile_init();
            for (uint32_t i = 0; i < RBLK_N; ++i) sub_binary_tile(i, RBLK_N + i, i);
            mul_binary_tile_init();
            for (uint32_t i = 0; i < RBLK_N; ++i) mul_binary_tile(i, 2 * RBLK_N + i, i);
            if (modulated) {
                for (uint32_t i = 0; i < RBLK_N; ++i) mul_binary_tile(i, 6, i);
                add_binary_tile_init();
                for (uint32_t i = 0; i < RBLK_N; ++i) add_binary_tile(i, 7, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_XLOC);
            for (uint32_t i = 0; i < RBLK_N; ++i) pack_tile<true>(i, CB_XLOC, r0 + i);
            tile_regs_release();
        } else {
            for (uint32_t i = 0; i < RBLK_N; ++i) {
                const uint32_t r = r0 + i;
                tile_regs_acquire();
                mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_S16);
                mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, mod_cst_tile(k_s1, r, is_first), 0, 4);
                mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, mod_cst_tile(k_sh, r, is_first), 0, 5);
                load(CB_XRES, r, 0);
                load(CB_STAT_MC, r, 1);
                load(CB_STAT_MC, MT + r, 2);
                fsub(0, 1, 0);
                fmul(0, 2, 0);
                fmul(0, 4, 0);
                fadd(0, 5, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, CB_XLOC, r);
                tile_regs_release();
            }
        }
    }
    cb_push_back(CB_XLOC, MT);
    cb_pop_front(CB_STAT_MC, 2 * MT);
    if (modulated) cb_pop_front(CB_S16, 1);
}

// Parallel TP K_QKV1: arg0==0 -> Q+K (2 cols -> CB_QK + RMS stat); arg0==1 -> zero-spill V (1 col -> CB_O8)!
LVA_OS void run_qkv1(const TOp& o, uint32_t act_base, uint32_t ff_base) {
    cb_point(CB_ACT, act_base, ACT_SLOTS * K_BLOCK * MT, T8);
    cb_point(CB_W8, o.a[OA_W], W_SLOTS * K_BLOCK, T8);

    if (o.arg0 != 0u) {
        // V owner core (D_TP .. 2*D_TP-1): 1 col, zero-spill across ALL 6 K-blocks!
        cb_point(CB_S16, o.a[OA_S16], 1, T16);
        cb_point(CB_O8, o.a[OA_O8], MT, T8);
        cb_wait_front(CB_S16, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, 0, r);
        mm_col_init<MT, true>(CB_ACT, CB_W8, K_BLOCK);
        for (uint32_t q = 0; q < N_KB_D; ++q) {
            cb_wait_front(CB_ACT, K_BLOCK * MT);
            cb_wait_front(CB_W8, K_BLOCK);
            mm_col_step<MT, true>(CB_ACT, CB_W8, K_BLOCK);
            cb_pop_front(CB_W8, K_BLOCK);
            cb_pop_front(CB_ACT, K_BLOCK * MT);
        }
        tile_regs_commit();
        cb_pop_front(CB_S16, 1);
        cb_reserve_back(CB_O8, MT);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t r = 0; r < MT; ++r) pack_tile<true>(r, CB_O8, r);
        tile_regs_release();
        cb_push_back(CB_O8, MT);
        return;
    }

    // Q+K owner core (0 .. D_TP-1): 2 cols -> CB_QK[0..2*MT-1] + packed [sum(Q^2), sum(K^2)] -> CB_O32!
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_QK, ff_base, 2 * MT, T32);
    cb_point(CB_O32, o.a[OA_O32], MT, T32);
    cb_wait_front(CB_S16, 2);

    if constexpr (MT <= 2) {
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t j = 0; j < 2; ++j) {
            for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, j, j * MT + r);
        }
        mm_col_init<MT, true>(CB_ACT, CB_W8, K_BLOCK);
        for (uint32_t q = 0; q < N_KB_D; ++q) {
            cb_wait_front(CB_ACT, K_BLOCK * MT);
            for (uint32_t j = 0; j < 2; ++j) {
                cb_wait_front(CB_W8, K_BLOCK);
                mm_col_step<MT, true>(CB_ACT, CB_W8, K_BLOCK, j * MT);
                cb_pop_front(CB_W8, K_BLOCK);
            }
            cb_pop_front(CB_ACT, K_BLOCK * MT);
        }
        tile_regs_commit();
        cb_reserve_back(CB_QK, 2 * MT);
        tile_regs_wait();
        for (uint32_t r = 0; r < 2 * MT; ++r) pack_to(r, CB_QK, r);
        tile_regs_release();
        cb_push_back(CB_QK, 2 * MT);
    } else {
        cb_point(CB_PART, o.a[OA_PART], 2 * MT, T32);
        for (uint32_t g = 0; g < 2u; ++g) {
            for (uint32_t j = 0; j < 2u; ++j) {
                if (g > 0) cb_wait_front(CB_PART, MT);
                tile_regs_acquire();
                if (g == 0) {
                    reconfig_data_format_srca(CB_S16);
                    copy_init(CB_S16);
                    for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, j, r);
                } else {
                    reconfig_data_format_srca(CB_PART);
                    copy_init(CB_PART);
                    for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_PART, r, r);
                }
                mm_col_init<MT, true>(CB_ACT, CB_W8, K_BLOCK);
                for (uint32_t ql = 0; ql < 3u; ++ql) {
                    if (j == 0) cb_wait_front(CB_ACT, (ql + 1u) * K_BLOCK * MT);
                    cb_wait_front(CB_W8, K_BLOCK);
                    mm_col_step<MT, true>(CB_ACT, CB_W8, K_BLOCK, 0, ql * K_BLOCK * MT);
                    cb_pop_front(CB_W8, K_BLOCK);
                }
                tile_regs_commit();
                if (g > 0) cb_pop_front(CB_PART, MT);
                const uint32_t dst_cb = (g == 0) ? CB_PART : CB_QK;
                cb_reserve_back(dst_cb, MT);
                tile_regs_wait();
                pack_reconfig_data_format(dst_cb);
                for (uint32_t r = 0; r < MT; ++r) pack_tile<true>(r, dst_cb, r);
                tile_regs_release();
                cb_push_back(dst_cb, MT);
            }
            cb_pop_front(CB_ACT, 3u * K_BLOCK * MT);
        }
    }
    cb_pop_front(CB_S16, 2);

    cb_wait_front(CB_QK, 2 * MT);
    cb_point(CB_SUM, o.a[OA_PART], 2 * MT, T32);
    cb_reserve_back(CB_SUM, 2 * MT);
    for (uint32_t half = 0; half < 2; ++half) {
        tile_regs_acquire();
        for (uint32_t r = 0; r < MT; ++r) {
            load(CB_QK, half * MT + r, r);
            fmul(r, r, r);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t r = 0; r < MT; ++r) pack_to(r, CB_SUM, half * MT + r);
        tile_regs_release();
    }
    cb_push_back(CB_SUM, 2 * MT);
    cb_wait_front(CB_SUM, 2 * MT);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST);
    for (uint32_t r = 0; r < MT; ++r) {
        mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, r, CST_L0, r);
        mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, MT + r, CST_L1, r);
    }
    transpose_dest_init<true, true>();
    for (uint32_t r = 0; r < MT; ++r) transpose_dest<true, true>(r);
    tile_regs_commit();
    cb_pop_front(CB_SUM, 2 * MT);
    cb_reserve_back(CB_O32, MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < MT; ++r) pack_to(r, CB_O32, r);
    tile_regs_release();
    cb_push_back(CB_O32, MT);
}

LVA_OS void run_qk_rope(const TOp& o, uint32_t ff_base, uint32_t stat_mc_base) {
    const uint32_t n16 = 2 + 2 * MT_S;
    cb_point(CB_QK, ff_base, 2 * MT, T32);
    cb_point(CB_STAT_MC, stat_mc_base, 2 * MT, T32);
    cb_point(CB_S16, o.a[OA_S16], n16, T16);
    cb_point(CB_SS, o.a[OA_SS], 2 * MT, T16);
    cb_point(CB_PEER, o.a[OA_PEER], 2 * MT, T16);
    cb_point(CB_O16, o.a[OA_O16], 2 * MT, T16);
    cb_point(CB_O8, o.a[OA_O8], MT, T8);

    cb_wait_front(CB_QK, 2 * MT);
    cb_wait_front(CB_STAT_MC, 2 * MT);
    cb_wait_front(CB_S16, n16);

    constexpr uint32_t RBLK_P = (MT >= 2) ? 2 : 1;
    cb_reserve_back(CB_O16, 2 * MT);
    cb_reserve_back(CB_SS, 2 * MT);
    for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t r0 = 0; r0 < MT; r0 += RBLK_P) {
            tile_regs_acquire();
            load(CB_S16, half, 2 * RBLK_P);
            for (uint32_t i = 0; i < RBLK_P; ++i) {
                load(CB_QK, half * MT + r0 + i, i);
                load(CB_STAT_MC, half * MT + r0 + i, RBLK_P + i);
                fmul(i, RBLK_P + i, i);
                fmul(i, 2 * RBLK_P, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < RBLK_P; ++i) {
                pack_to(i, CB_O16, half * MT + r0 + i);
                pack_to(i, CB_SS, half * MT + r0 + i);
            }
            tile_regs_release();
        }
    }
    cb_push_back(CB_O16, 2 * MT);
    cb_push_back(CB_SS, 2 * MT);
    cb_pop_front(CB_QK, 2 * MT);
    cb_pop_front(CB_STAT_MC, 2 * MT);

    cb_wait_front(CB_SS, 2 * MT);
    cb_wait_front(CB_PEER, 2 * MT);
    cb_reserve_back(CB_O16, MT);
    cb_reserve_back(CB_O8, MT);
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t out_cb = (half == 0) ? CB_O16 : CB_O8;
        for (uint32_t r0 = 0; r0 < MT; r0 += RBLK_P) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < RBLK_P; ++i) {
                const uint32_t r = r0 + i;
                const uint32_t rl = r % MT_S;
                load(CB_SS, half * MT + r, i);
                load(CB_S16, 2 + rl, RBLK_P + i);
                fmul(i, RBLK_P + i, i);
                load(CB_PEER, half * MT + r, 2 * RBLK_P + i);
                load(CB_S16, 2 + MT_S + rl, 3 * RBLK_P + i);
                fmul(2 * RBLK_P + i, 3 * RBLK_P + i, 2 * RBLK_P + i);
                fadd(i, 2 * RBLK_P + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < RBLK_P; ++i) pack_to(i, out_cb, r0 + i);
            tile_regs_release();
        }
    }
    cb_push_back(CB_O16, MT);
    cb_push_back(CB_O8, MT);
    cb_pop_front(CB_SS, 2 * MT);
    cb_pop_front(CB_PEER, 2 * MT);
    cb_pop_front(CB_S16, n16);
}

// ------------------------------------------------------------------ Online Streaming FlashAttention (K_ATTN1)
LVA_HOT void flash_chunk_online(uint32_t n_cur, uint32_t act_mask_bits, bool first_chunk, uint32_t ss_addr) {
    cb_wait_front(CB_KV8, KV8_SLOT_T);
    cb_point(CB_SS, ss_addr, n_cur, T16);
    cb_reserve_back(CB_SS, n_cur);

    tile_regs_acquire();
    reconfig_data_format(CB_KV8, CB_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, CB_KV8, 1, n_cur, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV8, 1, n_cur, 1, 1)));
    UNPACK(({
        for (uint32_t d = 0; d < HD_T; ++d) {
            llk_unpack_AB_matmul(CB_Q, CB_KV8, d, (d * 2u) * KV_CHUNK, n_cur, 1, 1);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, n_cur, 1, HD_T)));
    if (act_mask_bits) {
        mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_CONST);
        for (uint32_t i = 0; i < n_cur; ++i) {
            if (act_mask_bits & (1u << i)) mm_f<MathFidelity::LoFi>(CB_CONST, CB_CONST, CST_IDENT, CST_ACT_MSK, i);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n_cur; ++i) pack_to(i, CB_SS, i);
    tile_regs_release();
    cb_push_back(CB_SS, n_cur);
    cb_wait_front(CB_SS, n_cur);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n_cur; ++i) reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);

    const uint32_t m_dst_cb = first_chunk ? CB_MACC : CB_MCUR;
    reconfig_data_format(CB_CONST, CB_M);
    mul_bcast_cols_init(CB_CONST, CB_M);
    cb_reserve_back(m_dst_cb, 1);
    tile_regs_acquire();
    mul_tiles_bcast_cols(CB_CONST, CB_M, CST_ONES, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, m_dst_cb, 0);
    tile_regs_release();
    cb_push_back(m_dst_cb, 1);

    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<true>();
    tile_regs_acquire();
    for (uint32_t i = 0; i < n_cur; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        exp_tile<true>(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, n_cur);
    cb_reserve_back(CB_SS, n_cur);
    tile_regs_wait();
    for (uint32_t i = 0; i < n_cur; ++i) pack_to(i, CB_SS, i);
    tile_regs_release();
    cb_push_back(CB_SS, n_cur);
    cb_wait_front(CB_SS, n_cur);
    cb_pop_front(CB_M, 1);

    if (first_chunk) {
        cb_reserve_back(CB_LACC, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::LoFi>(CB_SS, CB_CONST);
        for (uint32_t i = 0; i < n_cur; ++i) mm_f<MathFidelity::LoFi>(CB_SS, CB_CONST, i, CST_ONES, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_LACC, 0);
        tile_regs_release();
        cb_push_back(CB_LACC, 1);
    } else {
        cb_wait_front(CB_MACC, 1);
        cb_wait_front(CB_LACC, 1);
        cb_wait_front(CB_MCUR, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::LoFi>(CB_SS, CB_CONST);
        for (uint32_t i = 0; i < n_cur; ++i) mm_f<MathFidelity::LoFi>(CB_SS, CB_CONST, i, CST_ONES, 0);
        reconfig_data_format_srca(CB_MACC);
        copy_init(CB_MACC);
        copy_tile(CB_MACC, 0, 1);
        copy_init(CB_MCUR);
        copy_tile(CB_MCUR, 0, 2);
        copy_init(CB_LACC);
        copy_tile(CB_LACC, 0, 6);
        binary_max_tile_init();
        binary_max_tile(1, 2, 3);
        sub_binary_tile_init();
        sub_binary_tile(1, 3, 4);
        sub_binary_tile(2, 3, 5);
        exp_tile_init<true>();
        exp_tile<true>(4);
        exp_tile<true>(5);
        mul_binary_tile_init();
        mul_binary_tile(6, 4, 6);
        mul_binary_tile(0, 5, 0);
        add_binary_tile_init();
        add_binary_tile(6, 0, 6);
        tile_regs_commit();

        cb_pop_front(CB_MACC, 1);
        cb_pop_front(CB_LACC, 1);
        cb_pop_front(CB_MCUR, 1);
        cb_reserve_back(CB_MACC, 1);
        cb_reserve_back(CB_LACC, 1);
        cb_reserve_back(CB_MCUR, 2);
        tile_regs_wait();
        pack_reconfig_data_format(CB_MACC);
        pack_tile<true>(3, CB_MACC, 0);
        pack_tile<true>(6, CB_LACC, 0);
        pack_tile<true>(4, CB_MCUR, 0);
        pack_tile<true>(5, CB_MCUR, 1);
        tile_regs_release();
        cb_push_back(CB_MACC, 1);
        cb_push_back(CB_LACC, 1);
        cb_push_back(CB_MCUR, 2);
    }

    if (!first_chunk) {
        cb_wait_front(CB_OACC, HD_T);
        cb_wait_front(CB_MCUR, 2);
    }
    tile_regs_acquire();
    reconfig_data_format(CB_KV8, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, CB_KV8, 0, HD_T, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV8, 0, HD_T, 1, 1)));
    UNPACK(({
        llk_unpack_AB_matmul_set_in1_column_stride(CB_KV8, 2u * KV_CHUNK);
        for (uint32_t i = 0; i < n_cur; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_KV8, i, KV_CHUNK + i, HD_T, 1, 1);
        }
        llk_unpack_AB_matmul_set_in1_column_stride(CB_KV8, 1);
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, HD_T, 1, n_cur)));
    if (!first_chunk) {
        reconfig_data_format_srca(CB_MCUR);
        copy_init(CB_MCUR);
        copy_tile(CB_MCUR, 1, 4);
        mul_binary_tile_init();
        for (uint32_t d = 0; d < HD_T; ++d) mul_binary_tile(d, 4, d);
        copy_init(CB_MCUR);
        copy_tile(CB_MCUR, 0, 4);
        copy_init(CB_OACC);
        copy_tile(CB_OACC, 0, 5);
        copy_tile(CB_OACC, 1, 6);
        mul_binary_tile_init();
        mul_binary_tile(5, 4, 5);
        mul_binary_tile(6, 4, 6);
        add_binary_tile_init();
        add_binary_tile(0, 5, 0);
        add_binary_tile(1, 6, 1);
        copy_init(CB_OACC);
        copy_tile(CB_OACC, 2, 5);
        copy_tile(CB_OACC, 3, 6);
        mul_binary_tile_init();
        mul_binary_tile(5, 4, 5);
        mul_binary_tile(6, 4, 6);
        add_binary_tile_init();
        add_binary_tile(2, 5, 2);
        add_binary_tile(3, 6, 3);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, n_cur);
    cb_pop_front(CB_KV8, KV8_SLOT_T);
    if (!first_chunk) {
        cb_pop_front(CB_OACC, HD_T);
        cb_pop_front(CB_MCUR, 2);
    }
    cb_reserve_back(CB_OACC, HD_T);
    tile_regs_wait();
    pack_reconfig_data_format(CB_OACC);
    for (uint32_t d = 0; d < HD_T; ++d) pack_tile<true>(d, CB_OACC, d);
    tile_regs_release();
    cb_push_back(CB_OACC, HD_T);
}

LVA_OS void run_attn1(const TOp& o) {
    const uint32_t active_kv = o.arg0;
    uint8_t valid_c[MAX_KV_TILES];
    uint32_t n_valid = 0;
    for (uint32_t kt = 0; kt < active_kv; ++kt) {
        const uint32_t code = kv_code(o.kvb, kt);
        if (code != 0) valid_c[n_valid++] = (uint8_t)code;
    }
    const uint32_t n_chunks = (n_valid + KV_CHUNK - 1u) / KV_CHUNK;

    cb_point(CB_Q, o.a[OA_Q], HD_T, T16);
    cb_point(CB_KV8, o.a[OA_KV], 2 * KV8_SLOT_T, T8);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_OACC, o.a[OA_OACC], 2 * HD_T, T32);
    cb_point(CB_MACC, o.a[OA_MACC], 2, T32);
    cb_point(CB_LACC, o.a[OA_LACC], 2, T32);
    cb_point(CB_MCUR, o.a[OA_MCUR], 4, T32);
    cb_point(CB_O8, o.a[OA_O8], HD_T, T8);

    auto chunk_act_mask = [&](uint32_t t0, uint32_t n_cur) -> uint32_t {
        uint32_t mb = 0;
        for (uint32_t i = 0; i < n_cur; ++i) {
            if (valid_c[t0 + i] == 2u) mb |= (1u << i);
        }
        return mb;
    };

    if constexpr (ACTION_MODE == 0) {
        // Parallel pos||neg: ONE single CFG pass per 4-core head rect!
        cb_wait_front(CB_Q, HD_T);
        for (uint32_t t0 = 0; t0 < n_valid; t0 += KV_CHUNK) {
            const uint32_t n_cur = (n_valid - t0 < KV_CHUNK) ? (n_valid - t0) : KV_CHUNK;
            flash_chunk_online(n_cur, chunk_act_mask(t0, n_cur), t0 == 0, o.a[OA_SS]);
        }
        cb_wait_front(CB_OACC, HD_T);
        cb_wait_front(CB_MACC, 1);
        cb_wait_front(CB_LACC, 1);
        tile_regs_acquire();
        load(CB_LACC, 0, 4);
        frecip(4);
        for (uint32_t d = 0; d < HD_T; ++d) {
            load(CB_OACC, d, d);
            fmul(d, 4, d);
        }
        tile_regs_commit();
        cb_pop_front(CB_OACC, HD_T);
        cb_pop_front(CB_MACC, 1);
        cb_pop_front(CB_LACC, 1);
        cb_pop_front(CB_Q, HD_T);

        cb_reserve_back(CB_O8, HD_T);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O8);
        for (uint32_t d = 0; d < HD_T; ++d) pack_tile<true>(d, CB_O8, d);
        tile_regs_release();
        cb_push_back(CB_O8, HD_T);
    } else {
        const uint32_t s = o.arg1;
        const uint32_t n_active_splits = o.arg2;
        cb_wait_front(CB_Q, HD_T);
        bool first = true;
        for (uint32_t ci = s; ci < n_chunks; ci += n_active_splits) {
            const uint32_t t0 = ci * KV_CHUNK;
            const uint32_t n_cur = (n_valid - t0 < KV_CHUNK) ? (n_valid - t0) : KV_CHUNK;
            flash_chunk_online(n_cur, chunk_act_mask(t0, n_cur), first, o.a[OA_SS]);
            first = false;
        }
        cb_pop_front(CB_Q, HD_T);

        if (s > 0) {
            cb_point(CB_O32, o.a[OA_O32], SPLIT_TILES, T32);
            cb_wait_front(CB_OACC, HD_T);
            cb_wait_front(CB_MACC, 1);
            cb_wait_front(CB_LACC, 1);
            tile_regs_acquire();
            for (uint32_t d = 0; d < HD_T; ++d) load(CB_OACC, d, d);
            load(CB_MACC, 0, 4);
            load(CB_LACC, 0, 5);
            tile_regs_commit();
            cb_pop_front(CB_OACC, HD_T);
            cb_pop_front(CB_MACC, 1);
            cb_pop_front(CB_LACC, 1);
            cb_reserve_back(CB_O32, SPLIT_TILES);
            tile_regs_wait();
            for (uint32_t t = 0; t < SPLIT_TILES; ++t) pack_to(t, CB_O32, t);
            tile_regs_release();
            cb_push_back(CB_O32, SPLIT_TILES);
        } else {
            if (n_active_splits > 1u) {
                const uint32_t n_merge = (n_active_splits - 1u) * SPLIT_TILES;
                cb_point(CB_S32, o.a[OA_S32], n_merge, T32);
                cb_wait_front(CB_S32, n_merge);
                for (uint32_t ms = 0; ms + 1u < n_active_splits; ++ms) {
                    const uint32_t base = ms * SPLIT_TILES;
                    cb_wait_front(CB_MACC, 1);
                    cb_wait_front(CB_LACC, 1);
                    tile_regs_acquire();
                    load(CB_MACC, 0, 0);
                    load(CB_S32, base + 4u, 1);
                    fmax(0, 1, 2);
                    fsub(0, 2, 3);
                    fexp(3);
                    fsub(1, 2, 4);
                    fexp(4);
                    load(CB_LACC, 0, 5);
                    fmul(5, 3, 5);
                    load(CB_S32, base + 5u, 6);
                    fmul(6, 4, 6);
                    fadd(5, 6, 5);
                    tile_regs_commit();
                    cb_pop_front(CB_MACC, 1);
                    cb_pop_front(CB_LACC, 1);
                    cb_reserve_back(CB_MACC, 1);
                    cb_reserve_back(CB_LACC, 1);
                    cb_reserve_back(CB_MCUR, 2);
                    tile_regs_wait();
                    pack_to(2, CB_MACC, 0);
                    pack_to(5, CB_LACC, 0);
                    pack_to(3, CB_MCUR, 0);
                    pack_to(4, CB_MCUR, 1);
                    tile_regs_release();
                    cb_push_back(CB_MACC, 1);
                    cb_push_back(CB_LACC, 1);
                    cb_push_back(CB_MCUR, 2);

                    cb_wait_front(CB_OACC, HD_T);
                    cb_wait_front(CB_MCUR, 2);
                    tile_regs_acquire();
                    load(CB_MCUR, 0, 6);
                    load(CB_MCUR, 1, 7);
                    for (uint32_t d = 0; d < HD_T; ++d) {
                        load(CB_OACC, d, d);
                        fmul(d, 6, d);
                        load(CB_S32, base + d, 4);
                        fmul(4, 7, 4);
                        fadd(d, 4, d);
                    }
                    tile_regs_commit();
                    cb_pop_front(CB_OACC, HD_T);
                    cb_pop_front(CB_MCUR, 2);
                    cb_reserve_back(CB_OACC, HD_T);
                    tile_regs_wait();
                    for (uint32_t d = 0; d < HD_T; ++d) pack_to(d, CB_OACC, d);
                    tile_regs_release();
                    cb_push_back(CB_OACC, HD_T);
                }
                cb_pop_front(CB_S32, n_merge);
            }

            cb_wait_front(CB_OACC, HD_T);
            cb_wait_front(CB_MACC, 1);
            cb_wait_front(CB_LACC, 1);
            tile_regs_acquire();
            load(CB_LACC, 0, 4);
            frecip(4);
            for (uint32_t d = 0; d < HD_T; ++d) {
                load(CB_OACC, d, d);
                fmul(d, 4, d);
            }
            tile_regs_commit();
            cb_pop_front(CB_OACC, HD_T);
            cb_pop_front(CB_MACC, 1);
            cb_pop_front(CB_LACC, 1);

            cb_reserve_back(CB_O8, HD_T);
            tile_regs_wait();
            pack_reconfig_data_format(CB_O8);
            for (uint32_t d = 0; d < HD_T; ++d) pack_tile<true>(d, CB_O8, d);
            tile_regs_release();
            cb_push_back(CB_O8, HD_T);
        }
    }
}

// ------------------------------------------------------------------ Single-Pass Text Cross-Attention (K_ATTN2)
LVA_OS void run_attn2(const TOp& o) {
    constexpr uint32_t KV_V = TXT_KV_TILES * HD_T;
    constexpr uint32_t KV_MSK = 2 * TXT_KV_TILES * HD_T;

    cb_point(CB_Q, o.a[OA_Q], HD_T, T16);
    cb_point(CB_KV, o.a[OA_KV], TXT_SLOT_T, T16);
    cb_point(CB_SS, o.a[OA_SS], TXT_KV_TILES, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_OCUR, o.a[OA_OCUR], HD_T, T32);
    cb_point(CB_MCUR, o.a[OA_MCUR], 2, T32);
    cb_point(CB_O8, o.a[OA_O8], HD_T, T8);

    cb_wait_front(CB_Q, HD_T);
    cb_wait_front(CB_KV, TXT_SLOT_T);

    cb_reserve_back(CB_SS, TXT_KV_TILES);
    tile_regs_acquire();
    reconfig_data_format(CB_KV, CB_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE>(CB_Q, CB_KV, 1, TXT_KV_TILES, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV, 1, TXT_KV_TILES, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_KV, HD_T)));
    for (uint32_t d = 0; d < HD_T; ++d) {
        UNPACK((llk_unpack_AB_matmul(CB_Q, CB_KV, d, d, TXT_KV_TILES, 1, 1)));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE>(0, TXT_KV_TILES, 1)));
    }
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_KV, 1)));
    mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_KV);
    for (uint32_t i = 0; i < TXT_KV_TILES; ++i) mm_f<MathFidelity::LoFi>(CB_CONST, CB_KV, CST_IDENT, KV_MSK + i, i);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < TXT_KV_TILES; ++i) pack_to(i, CB_SS, i);
    tile_regs_release();
    cb_push_back(CB_SS, TXT_KV_TILES);
    cb_wait_front(CB_SS, TXT_KV_TILES);

    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < TXT_KV_TILES; ++i) reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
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
    for (uint32_t i = 0; i < TXT_KV_TILES; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        exp_tile<true>(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, TXT_KV_TILES);
    cb_reserve_back(CB_SS, TXT_KV_TILES);
    tile_regs_wait();
    for (uint32_t i = 0; i < TXT_KV_TILES; ++i) pack_to(i, CB_SS, i);
    tile_regs_release();
    cb_push_back(CB_SS, TXT_KV_TILES);
    cb_wait_front(CB_SS, TXT_KV_TILES);
    cb_pop_front(CB_M, 1);

    cb_reserve_back(CB_MCUR, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::LoFi>(CB_SS, CB_CONST);
    for (uint32_t i = 0; i < TXT_KV_TILES; ++i) mm_f<MathFidelity::LoFi>(CB_SS, CB_CONST, i, CST_ONES, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MCUR, 0);
    tile_regs_release();
    cb_push_back(CB_MCUR, 1);

    cb_reserve_back(CB_OCUR, HD_T);
    tile_regs_acquire();
    reconfig_data_format(CB_KV, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE>(CB_SS, CB_KV, 0, HD_T, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV, 0, HD_T, 1, 1)));
    for (uint32_t i = 0; i < TXT_KV_TILES; ++i) {
        UNPACK((llk_unpack_AB_matmul(CB_SS, CB_KV, i, KV_V + i * HD_T, HD_T, 1, 1)));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE>(0, HD_T, 1)));
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < HD_T; ++d) pack_to(d, CB_OCUR, d);
    tile_regs_release();
    cb_push_back(CB_OCUR, HD_T);
    cb_pop_front(CB_SS, TXT_KV_TILES);
    cb_pop_front(CB_KV, TXT_SLOT_T);
    cb_pop_front(CB_Q, HD_T);

    cb_wait_front(CB_OCUR, HD_T);
    cb_wait_front(CB_MCUR, 1);
    tile_regs_acquire();
    load(CB_MCUR, 0, 4);
    frecip(4);
    reconfig_data_format_srca(CB_OCUR);
    copy_init(CB_OCUR);
    for (uint32_t d = 0; d < HD_T; ++d) copy_tile(CB_OCUR, d, d);
    mul_binary_tile_init();
    for (uint32_t d = 0; d < HD_T; ++d) mul_binary_tile(d, 4, d);
    tile_regs_commit();
    cb_pop_front(CB_OCUR, HD_T);
    cb_pop_front(CB_MCUR, 1);
    cb_reserve_back(CB_O8, HD_T);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O8);
    for (uint32_t d = 0; d < HD_T; ++d) pack_tile<true>(d, CB_O8, d);
    tile_regs_release();
    cb_push_back(CB_O8, HD_T);
}

// Row-Parallel K_O1, K_O2, K_FF2 -> local partial -> Fabric AllReduce -> canonical fp32 sum + bias + gate + CB_XRES!
LVA_OS void run_proj_res_tp(const TOp& o, uint32_t act_base, uint32_t A) {
    const uint32_t is_first = o.arg0;
    const uint32_t ar_slot = o.arg1;
    const bool has_gate = (o.kind != K_O2);
    const uint32_t n16 = has_gate ? 2u : 1u;
    const uint32_t k_gate = (o.kind == K_O1) ? 2u : 5u;
    const uint32_t n_kb = (o.kind == K_FF2) ? N_KB_F_TP : N_KB_O;
    const uint32_t kb_w = (o.kind == K_FF2) ? K_BLOCK : K_BLOCK_O;
    const uint32_t ar_base = A + AR_SANCTUARY_OFF + ar_slot * AR_SLOT_BYTES;
    const uint32_t my_ar = ar_base + MY_COORD * AR_PART_BYTES;

    constexpr uint32_t O_AR_CB = AR_BFP8 ? CB_O8 : (AR_FP32 ? CB_O32 : CB_O16);
    constexpr uint32_t AR_CB = AR_BFP8 ? CB_W8 : (AR_FP32 ? CB_S32 : CB_PEER);

    cb_point(CB_ACT, act_base, ACT_SLOTS * kb_w * MT, T8);
    cb_point(CB_W8, o.a[OA_W], W_SLOTS * kb_w, T8);
    cb_point(CB_S16, o.a[OA_S16], n16, T16);
    cb_point(O_AR_CB, my_ar, MT, AR_TILE_BYTES);

    // 1. Local partial matmul (Chip 0 folds bias in full fp32 before matmul -> ZERO post-AR bias add!)
    cb_wait_front(CB_S16, n16);
    tile_regs_acquire();
    if constexpr (MY_COORD == 0u) {
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, 0, r);
    }
    mm_col_init<MT, true>(CB_ACT, CB_W8, kb_w);
    for (uint32_t q = 0; q < n_kb; ++q) {
        cb_wait_front(CB_ACT, kb_w * MT);
        cb_wait_front(CB_W8, kb_w);
        mm_col_step<MT, true>(CB_ACT, CB_W8, kb_w);
        cb_pop_front(CB_ACT, kb_w * MT);
        cb_pop_front(CB_W8, kb_w);
    }
    tile_regs_commit();
    cb_reserve_back(O_AR_CB, MT);
    tile_regs_wait();
    pack_reconfig_data_format(O_AR_CB);
    for (uint32_t r = 0; r < MT; ++r) pack_tile<true>(r, O_AR_CB, r);
    tile_regs_release();
    cb_push_back(O_AR_CB, MT);

    // 2. Wait for all TP_SIZE chip partials in AR_CB -> canonical chip-order fp32 sum + optional gate + CB_XRES!
    cb_point(AR_CB, ar_base, TP_SIZE * MT, AR_TILE_BYTES);
    cb_wait_front(AR_CB, TP_SIZE * MT);
    cb_wait_front(CB_XRES, MT);

    cb_point(CB_SUM, o.a[OA_PART], 2 * MT, T32);
    cb_reserve_back(CB_XRES, MT);
    cb_reserve_back(CB_SUM, 2 * MT);

    constexpr uint32_t RBLK_R = (MT >= 2) ? 2 : 1;
    for (uint32_t r0 = 0; r0 < MT; r0 += RBLK_R) {
        const uint32_t cg0 = has_gate ? mod_cst_tile(k_gate, r0, is_first) : 0u;
        const bool same_g = (RBLK_R == 1) || (!has_gate) || (mod_cst_tile(k_gate, r0 + 1u, is_first) == cg0);
        tile_regs_acquire();
        // Extract gate FIRST while DST is zeroed (DST[6], optional DST[7])
        if (has_gate) {
            mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_S16);
            mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, cg0, 1, 6);
            if (!same_g) {
                mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, mod_cst_tile(k_gate, r0 + 1u, is_first), 1, 7);
            }
        }
        // Canonical chip-order sum: DST[2..2+RBLK_R-1] = p[0] + p[1] (+ p[2] + p[3])
        if constexpr (!AR_FP32) {
            add_acc_init(AR_CB, AR_CB);
            for (uint32_t i = 0; i < RBLK_R; ++i) {
                add_acc(AR_CB, AR_CB, 0u * MT + r0 + i, 1u * MT + r0 + i, 2u + i);
            }
            if constexpr (TP_SIZE == 4u) {
                for (uint32_t i = 0; i < RBLK_R; ++i) {
                    add_acc(AR_CB, AR_CB, 2u * MT + r0 + i, 3u * MT + r0 + i, 2u + i);
                }
            }
        } else {
            reconfig_data_format_srca(AR_CB);
            copy_init(AR_CB);
            for (uint32_t i = 0; i < RBLK_R; ++i) copy_tile(AR_CB, 0u * MT + r0 + i, 2u + i);
            for (uint32_t cc = 1u; cc < TP_SIZE; ++cc) {
                copy_init(AR_CB);
                for (uint32_t i = 0; i < RBLK_R; ++i) copy_tile(AR_CB, cc * MT + r0 + i, 4u + i);
                add_binary_tile_init();
                for (uint32_t i = 0; i < RBLK_R; ++i) add_binary_tile(2u + i, 4u + i, 2u + i);
            }
        }
        if (has_gate) {
            mul_binary_tile_init();
            for (uint32_t i = 0; i < RBLK_R; ++i) mul_binary_tile(2u + i, same_g ? 6u : (6u + i), 2u + i);
        }
        // Load CB_XRES -> DST[0..RBLK_R-1], add -> x_new, square -> DST[2..2+RBLK_R-1]
        reconfig_data_format_srca(CB_XRES);
        copy_init(CB_XRES);
        for (uint32_t i = 0; i < RBLK_R; ++i) copy_tile(CB_XRES, r0 + i, i);
        add_binary_tile_init();
        for (uint32_t i = 0; i < RBLK_R; ++i) add_binary_tile(i, 2u + i, i);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < RBLK_R; ++i) mul_binary_tile(i, i, 2u + i);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES);
        for (uint32_t i = 0; i < RBLK_R; ++i) {
            pack_tile<true>(i, CB_XRES, r0 + i);
            pack_tile<true>(i, CB_SUM, r0 + i);
            pack_tile<true>(2u + i, CB_SUM, MT + r0 + i);
        }
        tile_regs_release();
    }
    cb_pop_front(CB_XRES, MT);
    cb_push_back(CB_XRES, MT);
    cb_pop_front(AR_CB, TP_SIZE * MT);
    cb_pop_front(CB_S16, n16);
    cb_push_back(CB_SUM, 2 * MT);
    cb_wait_front(CB_SUM, 2 * MT);

    // 3. Emit compact LN stats -> CB_O32 (safe to re-point CB_O32 because BRISC popped phase-1 O_AR_CB before AR!)
    cb_point(CB_O32, o.a[OA_O32], MT, T32);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST);
    for (uint32_t r = 0; r < MT; ++r) {
        mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, r, CST_L0, r);
        mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, MT + r, CST_L1, r);
    }
    transpose_dest_init<true, true>();
    for (uint32_t r = 0; r < MT; ++r) transpose_dest<true, true>(r);
    tile_regs_commit();
    cb_pop_front(CB_SUM, 2 * MT);
    cb_reserve_back(CB_O32, MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < MT; ++r) pack_to(r, CB_O32, r);
    tile_regs_release();
    cb_push_back(CB_O32, MT);
}

LVA_OS void run_q2(const TOp& o, uint32_t act_base, uint32_t ff_base) {
    cb_point(CB_ACT, act_base, ACT_SLOTS * K_BLOCK * MT, T8);
    cb_point(CB_W8, o.a[OA_W], W_SLOTS * K_BLOCK, T8);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_QK, ff_base, 2 * MT, T32);
    cb_point(CB_O32, o.a[OA_O32], MT, T32);

    cb_wait_front(CB_S16, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_S16);
    copy_init(CB_S16);
    for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, 0, r);
    mm_col_init<MT, true>(CB_ACT, CB_W8, K_BLOCK);
    for (uint32_t q = 0; q < N_KB_D; ++q) {
        cb_wait_front(CB_ACT, K_BLOCK * MT);
        cb_wait_front(CB_W8, K_BLOCK);
        mm_col_step<MT, true>(CB_ACT, CB_W8, K_BLOCK);
        cb_pop_front(CB_ACT, K_BLOCK * MT);
        cb_pop_front(CB_W8, K_BLOCK);
    }
    tile_regs_commit();
    cb_pop_front(CB_S16, 1);

    cb_reserve_back(CB_QK, MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < MT; ++r) pack_to(r, CB_QK, r);
    tile_regs_release();
    cb_push_back(CB_QK, MT);
    cb_wait_front(CB_QK, MT);

    cb_point(CB_SUM, ff_base + MT * T32, MT, T32);
    tile_regs_acquire();
    for (uint32_t r = 0; r < MT; ++r) {
        load(CB_QK, r, r);
        fmul(r, r, r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_SUM, MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < MT; ++r) pack_to(r, CB_SUM, r);
    tile_regs_release();
    cb_push_back(CB_SUM, MT);
    cb_wait_front(CB_SUM, MT);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST);
    for (uint32_t r = 0; r < MT; ++r) mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, r, CST_L0, r);
    transpose_dest_init<true, true>();
    for (uint32_t r = 0; r < MT; ++r) transpose_dest<true, true>(r);
    tile_regs_commit();
    cb_pop_front(CB_SUM, MT);
    cb_reserve_back(CB_O32, MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < MT; ++r) pack_to(r, CB_O32, r);
    tile_regs_release();
    cb_push_back(CB_O32, MT);
}

LVA_OS void run_q2_norm(const TOp& o, uint32_t ff_base, uint32_t stat_mc_base) {
    cb_point(CB_QK, ff_base, 2 * MT, T32);
    cb_point(CB_STAT_MC, stat_mc_base, 2 * MT, T32);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O16, o.a[OA_O16], MT, T16);

    cb_wait_front(CB_QK, MT);
    cb_wait_front(CB_STAT_MC, MT);
    cb_wait_front(CB_S16, 1);

    constexpr uint32_t RBLK_Q = (MT >= 2) ? 2 : 1;
    cb_reserve_back(CB_O16, MT);
    for (uint32_t r0 = 0; r0 < MT; r0 += RBLK_Q) {
        tile_regs_acquire();
        load(CB_S16, 0, 2 * RBLK_Q);
        for (uint32_t i = 0; i < RBLK_Q; ++i) {
            load(CB_QK, r0 + i, i);
            load(CB_STAT_MC, r0 + i, RBLK_Q + i);
            fmul(i, RBLK_Q + i, i);
            fmul(i, 2 * RBLK_Q, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < RBLK_Q; ++i) pack_to(i, CB_O16, r0 + i);
        tile_regs_release();
    }
    cb_push_back(CB_O16, MT);
    cb_pop_front(CB_QK, MT);
    cb_pop_front(CB_STAT_MC, MT);
    cb_pop_front(CB_S16, 1);
}

LVA_OS void run_ff1(const TOp& o, uint32_t act_base, uint32_t ff_base) {
    const uint32_t nc = o.arg0;
    cb_point(CB_ACT, act_base, ACT_SLOTS * K_BLOCK * MT, T8);
    cb_point(CB_W8, o.a[OA_W], W_SLOTS * K_BLOCK, T8);
    cb_point(CB_S16, o.a[OA_S16], nc, T16);
    cb_point(CB_FF, ff_base, MAX_FF_COLS * MT, T8);

    cb_wait_front(CB_S16, nc);
    if constexpr (MT <= 2) {
        // Zero-spill fast path: MAX_FF_COLS * MT <= 3 * 2 = 6 <= 8 DST regs for BOTH MT=1 and MT=2!
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t j = 0; j < nc; ++j) {
            for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, j, j * MT + r);
        }
        mm_col_init<MT, true>(CB_ACT, CB_W8, K_BLOCK);
        for (uint32_t q = 0; q < N_KB_D; ++q) {
            cb_wait_front(CB_ACT, K_BLOCK * MT);
            for (uint32_t j = 0; j < nc; ++j) {
                cb_wait_front(CB_W8, K_BLOCK);
                mm_col_step<MT, true>(CB_ACT, CB_W8, K_BLOCK, j * MT);
                cb_pop_front(CB_W8, K_BLOCK);
            }
            cb_pop_front(CB_ACT, K_BLOCK * MT);
        }
        fast_gelu_init();
        for (uint32_t t = 0; t < nc * MT; ++t) fast_gelu(t);
        tile_regs_commit();
        cb_reserve_back(CB_FF, nc * MT);
        tile_regs_wait();
        for (uint32_t t = 0; t < nc * MT; ++t) pack_to(t, CB_FF, t);
        tile_regs_release();
        cb_push_back(CB_FF, nc * MT);
    } else {
        // 3-KB grouped path (MT == 8 or 4): holds 3 KBs in CB_ACT simultaneously -> only 1 spill/col!
        cb_point(CB_PART, o.a[OA_PART], MAX_FF_COLS * MT, T32);
        for (uint32_t g = 0; g < 2u; ++g) {
            for (uint32_t j = 0; j < nc; ++j) {
                if (g > 0) cb_wait_front(CB_PART, MT);
                tile_regs_acquire();
                if (g == 0) {
                    reconfig_data_format_srca(CB_S16);
                    copy_init(CB_S16);
                    for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, j, r);
                } else {
                    reconfig_data_format_srca(CB_PART);
                    copy_init(CB_PART);
                    for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_PART, r, r);
                }
                mm_col_init<MT, true>(CB_ACT, CB_W8, K_BLOCK);
                for (uint32_t ql = 0; ql < 3u; ++ql) {
                    if (j == 0) cb_wait_front(CB_ACT, (ql + 1u) * K_BLOCK * MT);
                    cb_wait_front(CB_W8, K_BLOCK);
                    mm_col_step<MT, true>(CB_ACT, CB_W8, K_BLOCK, 0, ql * K_BLOCK * MT);
                    cb_pop_front(CB_W8, K_BLOCK);
                }
                if (g == 1u) {
                    fast_gelu_init();
                    for (uint32_t r = 0; r < MT; ++r) fast_gelu(r);
                }
                tile_regs_commit();
                if (g > 0) cb_pop_front(CB_PART, MT);
                const uint32_t dst_cb = (g == 0) ? CB_PART : CB_FF;
                cb_reserve_back(dst_cb, MT);
                tile_regs_wait();
                pack_reconfig_data_format(dst_cb);
                for (uint32_t r = 0; r < MT; ++r) pack_tile<true>(r, dst_cb, r);
                tile_regs_release();
                cb_push_back(dst_cb, MT);
            }
            cb_pop_front(CB_ACT, 3u * K_BLOCK * MT);
        }
    }
    cb_pop_front(CB_S16, nc);
}

LVA_OS void run_out(const TOp& o, uint32_t act_base) {
    const uint32_t is_first = o.arg0 & 1u;
    const uint32_t delta_bits = o.arg1;
    const uint32_t g_pos_bits = o.arg2;
    const uint32_t g_neg_bits = o.arg3;
    const uint32_t n16 = ACTION_MODE ? 2u : 1u;

    cb_point(CB_ACT, act_base, ACT_SLOTS * K_BLOCK * MT, T8);
    cb_point(CB_W16, o.a[OA_W], 2 * K_BLOCK, T16);
    cb_point(CB_S16, o.a[OA_S16], n16, T16);
    cb_point(CB_S32, o.a[OA_S32], MT_S, T32);
    cb_point(CB_TMP, o.a[OA_TMP], MT, T32);
    cb_point(CB_O32, o.a[OA_O32], MT_S, T32);

    cb_wait_front(CB_S16, n16);
    cb_wait_front(CB_S32, MT_S);

    tile_regs_acquire();
    reconfig_data_format_srca(CB_S16);
    copy_init(CB_S16);
    for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, 0, r);
    mm_col_init<MT, true>(CB_ACT, CB_W16, K_BLOCK);
    for (uint32_t q = 0; q < N_KB_D; ++q) {
        cb_wait_front(CB_ACT, K_BLOCK * MT);
        cb_wait_front(CB_W16, K_BLOCK);
        mm_col_step<MT, true>(CB_ACT, CB_W16, K_BLOCK);
        cb_pop_front(CB_ACT, K_BLOCK * MT);
        cb_pop_front(CB_W16, K_BLOCK);
    }
    tile_regs_commit();
    cb_reserve_back(CB_TMP, MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < MT; ++r) pack_to(r, CB_TMP, r);
    tile_regs_release();
    cb_push_back(CB_TMP, MT);
    cb_wait_front(CB_TMP, MT);

    cb_reserve_back(CB_O32, MT_S);
    for (uint32_t r = 0; r < MT_S; ++r) {
        tile_regs_acquire();
        load(CB_S32, r, 0);
        if (!ACTION_MODE && is_first && r == 0) {
            // Frame 0 stays pinned to init_latent!
        } else {
            load(CB_TMP, r, 1);
            if constexpr (B_CFG == 2) {
                fscale(1, g_pos_bits);
                load(CB_TMP, MT_S + r, 2);
                fscale(2, g_neg_bits);
                fadd(1, 2, 1);
            }
            fscale(1, delta_bits);
            fadd(0, 1, 0);
            if constexpr (ACTION_MODE != 0) {
                load(CB_S16, 1, 3);
                fmul(0, 3, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_O32, r);
        tile_regs_release();
    }
    cb_push_back(CB_O32, MT_S);
    cb_pop_front(CB_TMP, MT);
    cb_pop_front(CB_S32, MT_S);
    cb_pop_front(CB_S16, n16);
}

}  // namespace

void kernel_main() {
    const uint32_t lin = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_ACT, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);
    const uint32_t A = cbase(CB_ARENA);
    const uint32_t act_base = cbase(CB_ACT);
    const uint32_t xloc_base = cbase(CB_XLOC);
    const uint32_t ff_base = cbase(CB_FF);
    const uint32_t stat_mc_base = cbase(CB_STAT_MC);

    TOp o;
    bool had_in = false;
    while (true) {
        read_opd(o);
        if (o.kind == K_DONE) break;
        switch (o.kind) {
            case K_IN: had_in = true; run_in(o); break;
            case K_NORM: run_norm(o, xloc_base, stat_mc_base); break;
            case K_QKV1: run_qkv1(o, act_base, ff_base); break;
            case K_QK_ROPE: run_qk_rope(o, ff_base, stat_mc_base); break;
            case K_ATTN1: run_attn1(o); break;
            case K_O1:
            case K_O2:
            case K_FF2: run_proj_res_tp(o, act_base, A); break;
            case K_Q2: run_q2(o, act_base, ff_base); break;
            case K_Q2_NORM: run_q2_norm(o, ff_base, stat_mc_base); break;
            case K_ATTN2: run_attn2(o); break;
            case K_FF1: run_ff1(o, act_base, ff_base); break;
            case K_OUT: run_out(o, act_base); break;
            case K_REDUCE_L1: run_reduce_l1(o); break;
            case K_HUB_STAT: run_hub_stat_tp(o, A); break;
            default: break;
        }
    }
    if (lin < D_T && had_in) {
        cb_wait_front(CB_XRES, MT);
        cb_pop_front(CB_XRES, MT);
    }
    cb_pop_front(CB_CONST, CST_N);
}
