// SPDX-License-Identifier: Apache-2.0
//
// LingBot-VA 30-layer Wan2.2 DiT persistent megakernel — TRISC:
//   - Permanent L1 fp32 residual CB_XRES on owners 0..95
//   - 2-level fp32 LayerNorm (mu, rstd) & full-width RMSNorm(3072) reductions
//   - Compact 1-tile AdaLN modulation extraction via exact E_k @ MOD matmul
//   - Double-buffered K-block (K_BLOCK=16) bfp8 matmuls across MT in {1, 2, 8}
//   - Exact [even|odd] complex 3D RoPE via peer-exchanged halves
//   - Online streaming FlashAttention (arbitrary active_kv_tiles up to 80!)
//   - Single-pass pad-collapsed text Cross-Attention (T_TXT=2)
//   - Degree-9 Horner GELU-tanh + CFG + FlowMatch Euler step with is_first_chunk conditioning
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
#include "lva_defs.hpp"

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
using namespace lvd;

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

// Full-ROWS block matmul init + step (rt_dim = ROWS = 8 for MT=8 -> reuses W in SrcA across all 8 rows!)
template <uint32_t ROWS, bool COL_MAJOR = false>
ALWI void mm_col_init(uint32_t in0, uint32_t wcb, uint32_t kt) {
    reconfig_data_format(wcb, in0);
    const uint32_t kstride = COL_MAJOR ? 1u : kt;
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(in0, wcb, 0, 1, ROWS)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, 1, ROWS, kstride)));
}
template <uint32_t ROWS, bool COL_MAJOR = false>
LVA_NOINL void mm_col_step(uint32_t in0, uint32_t wcb, uint32_t kt, uint32_t dst_base = 0, uint32_t ta_base = 0) {
    const uint32_t kstride = COL_MAJOR ? 1u : kt;
    for (uint32_t k = 0; k < kt; ++k) {
        const uint32_t ta0 = ta_base + (COL_MAJOR ? (k * ROWS) : k);
        UNPACK((llk_unpack_AB_matmul(in0, wcb, ta0, k, 1, ROWS, kstride)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(dst_base, 1, ROWS)));
    }
}
template <uint32_t ROWS, bool COL_MAJOR = false>
LVA_NOINL void mm_col_acc(uint32_t in0, uint32_t wcb, uint32_t kt, uint32_t dst_base = 0) {
    mm_col_init<ROWS, COL_MAJOR>(in0, wcb, kt);
    mm_col_step<ROWS, COL_MAJOR>(in0, wcb, kt, dst_base);
}

LVA_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
LVA_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
LVA_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
LVA_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
LVA_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
LVA_NOINL void fexp(uint32_t a) {
    exp_tile_init<true>();
    exp_tile<true>(a);
}
LVA_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
LVA_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
LVA_NOINL void fadd_scalar(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    add_unary_tile(a, bits);
}
LVA_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

// Extract modulation vector row k (0..5) for row tile r into DST[dst] (which MUST be zeroed in current acquire!)
//   Video is_first: r % MT_S == 0 uses CST_E6 + k (t=0), else CST_E0 + k (t=t_s)
//   Action is_first: uses CST_EF0 + k (t=0 on rows 0..3, t=t_s on rows 4..31)
//   Otherwise: uses CST_E0 + k (t=t_s)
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
    for (uint32_t i = 0; i < OD_A; ++i) {
        f[i] = read_tile_value(CB_OPD, 0, i);
    }
    if (o.kind != K_NOP && o.kind != K_DONE) {
        for (uint32_t i = 0; i < OA_N; ++i) {
            o.a[i] = read_tile_value(CB_OPD, 0, OD_A + i);
        }
        if (o.kind == K_ATTN1) {
            for (uint32_t i = 0; i < 5; ++i) {
                o.kvb[i] = read_tile_value(CB_OPD, 0, OD_KVB + i);
            }
        }
    }
    cb_pop_front(CB_OPD, 1);
}

// ------------------------------------------------------------------ Compact 1-Tile Reducers (96..103) & Hub (109)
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

LVA_HOT void run_hub_stat_clean(const TOp& o) {
    const uint32_t mode = o.arg0;
    const uint32_t out_n = (mode == STAT_RMS1) ? MT : (2 * MT);
    cb_point(CB_S32, o.a[OA_STAT], N_REDUCERS, T32);
    cb_point(CB_SUM, o.a[OA_STAT] + HUB_SUM_OFF, 1, T32);
    cb_point(CB_O32, o.a[OA_O32], out_n, T32);
    cb_wait_front(CB_S32, N_REDUCERS);

    // 1. Sum 8 compact reducer tiles in exact fp32, scale by 1/3072 once, transpose P -> P^T into CB_SUM[0]!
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
    cb_wait_front(CB_SUM, 1);

    // 2. Extract col 2*r (E[x_r]) and col 2*r+1 (E[x_r^2]) via 1 mm_f per row tile (8x fewer matmuls!)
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
                fmul(i, i, 2 * RBLK + i);                // mu^2
                fsub(RBLK + i, 2 * RBLK + i, RBLK + i);  // E[x^2] - mu^2
                fmax(RBLK + i, 6, RBLK + i);             // max(var, 0)
                fadd_scalar(RBLK + i, EPS_BITS);
            }
            rsqrt_tile_init();
            for (uint32_t i = 0; i < RBLK; ++i) {
                rsqrt_tile(RBLK + i);
            }
        } else {
            for (uint32_t i = 0; i < RBLK; ++i) {
                fadd_scalar(i, EPS_BITS);
            }
            if (mode == STAT_RMS2) {
                for (uint32_t i = 0; i < RBLK; ++i) {
                    fadd_scalar(RBLK + i, EPS_BITS);
                }
            }
            rsqrt_tile_init();
            for (uint32_t i = 0; i < RBLK; ++i) {
                rsqrt_tile(i);
            }
            if (mode == STAT_RMS2) {
                for (uint32_t i = 0; i < RBLK; ++i) {
                    rsqrt_tile(RBLK + i);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < RBLK; ++i) {
            pack_to(i, CB_O32, r0 + i);
            if (mode != STAT_RMS1) {
                pack_to(RBLK + i, CB_O32, MT + r0 + i);
            }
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

    // 1. Compute x_emb[0..MT_S-1] = x_cur @ W_in + b_in, replicate across B_CFG into CB_XRES
    tile_regs_acquire();
    for (uint32_t r = 0; r < MT_S; ++r) {
        load(CB_S16, 0, r);
    }
    mm_col_acc<MT_S>(CB_X32, CB_W16, KIN_T);
    tile_regs_commit();

    cb_reserve_back(CB_XRES, MT);
    tile_regs_wait();
    for (uint32_t cfg = 0; cfg < B_CFG; ++cfg) {
        for (uint32_t r = 0; r < MT_S; ++r) {
            pack_to(r, CB_XRES, cfg * MT_S + r);
        }
    }
    tile_regs_release();
    cb_push_back(CB_XRES, MT);
    cb_pop_front(CB_X32, MT_S * KIN_T);
    cb_pop_front(CB_W16, KIN_T);
    cb_pop_front(CB_S16, 1);

    // 2. Compute LN stats [x @ CST_L0 + x^2 @ CST_L1] -> CB_O32 using strictly TRISC->TRISC CB_SUM!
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
    for (uint32_t r = 0; r < 2 * MT_S; ++r) {
        pack_to(r, CB_SUM, r);
    }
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
    for (uint32_t r = 0; r < MT_S; ++r) {
        transpose_dest<true, true>(r);
    }
    tile_regs_commit();
    cb_pop_front(CB_SUM, 2 * MT_S);
    cb_reserve_back(CB_O32, MT);
    tile_regs_wait();
    for (uint32_t cfg = 0; cfg < B_CFG; ++cfg) {
        for (uint32_t r = 0; r < MT_S; ++r) {
            pack_to(r, CB_O32, cfg * MT_S + r);
        }
    }
    tile_regs_release();
    cb_push_back(CB_O32, MT);
}

// Unified LayerNorm + optional AdaLN modulation -> CB_XLOC (peeks CB_XRES, pops CB_STAT_MC!)
LVA_OS void run_norm(const TOp& o, uint32_t xloc_base, uint32_t stat_mc_base) {
    const uint32_t sub = o.arg0;
    const uint32_t is_first = o.arg1;
    const bool modulated = (sub != NORM_2_PLAIN);
    const uint32_t k_sh = (sub == NORM_3) ? 3u : 0u;  // shift row in MOD tile (0 for norm1/out, 3 for norm3)
    const uint32_t k_s1 = k_sh + 1u;                  // 1+scale row in MOD tile (1 for norm1/out, 4 for norm3)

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
            // Extract shift (DST[7]) & s1 (DST[6]) ONCE for both rows while DST is zeroed!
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
                copy_tile(CB_STAT_MC, r0 + i, RBLK_N + i);       // mu
                copy_tile(CB_STAT_MC, MT + r0 + i, 2 * RBLK_N + i);  // rstd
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
    if (modulated) {
        cb_pop_front(CB_S16, 1);
    }
}

// K-outer 3-col QKV1 -> bfp8 V to CB_O8, Q&K to CB_QK (aliased to CB_FF), packed [sum(Q^2), sum(K^2)] to CB_O32
LVA_OS void run_qkv1(const TOp& o, uint32_t act_base, uint32_t ff_base) {
    cb_point(CB_ACT, act_base, ACT_SLOTS * K_BLOCK * MT, T8);
    cb_point(CB_W8, o.a[OA_W], W_SLOTS * K_BLOCK, T8);
    cb_point(CB_S16, o.a[OA_S16], 3, T16);
    cb_point(CB_QK, ff_base, 2 * MT, T32);
    cb_point(CB_O8, o.a[OA_O8], MT, T8);
    cb_point(CB_O32, o.a[OA_O32], MT, T32);

    cb_wait_front(CB_S16, 3);
    if constexpr (MT <= 2) {
        // Zero-spill fast path: keep all 3 * MT <= 6 accumulators live in DST across all 6 K-blocks!
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t j = 0; j < 3; ++j) {
            for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, j, j * MT + r);
        }
        mm_col_init<MT, true>(CB_ACT, CB_W8, K_BLOCK);
        for (uint32_t q = 0; q < N_KB_D; ++q) {
            cb_wait_front(CB_ACT, K_BLOCK * MT);
            for (uint32_t j = 0; j < 3; ++j) {
                cb_wait_front(CB_W8, K_BLOCK);
                mm_col_step<MT, true>(CB_ACT, CB_W8, K_BLOCK, j * MT);
                cb_pop_front(CB_W8, K_BLOCK);
            }
            cb_pop_front(CB_ACT, K_BLOCK * MT);
        }
        tile_regs_commit();
        cb_reserve_back(CB_QK, 2 * MT);
        cb_reserve_back(CB_O8, MT);
        tile_regs_wait();
        for (uint32_t r = 0; r < 2 * MT; ++r) {
            pack_to(r, CB_QK, r);
        }
        for (uint32_t r = 0; r < MT; ++r) {
            pack_to(2 * MT + r, CB_O8, r);
        }
        tile_regs_release();
        cb_push_back(CB_QK, 2 * MT);
        cb_push_back(CB_O8, MT);
    } else {
        // 3-KB grouped path (MT == 8): holds all 3 K-blocks in CB_ACT simultaneously -> 1 spill/col instead of 5!
        cb_point(CB_PART, o.a[OA_PART], 3 * MT, T32);
        for (uint32_t g = 0; g < 2u; ++g) {
            for (uint32_t j = 0; j < 3u; ++j) {
                if (g > 0) {
                    cb_wait_front(CB_PART, MT);
                }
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
                    if (j == 0) {
                        cb_wait_front(CB_ACT, (ql + 1u) * K_BLOCK * MT);
                    }
                    cb_wait_front(CB_W8, K_BLOCK);
                    mm_col_step<MT, true>(CB_ACT, CB_W8, K_BLOCK, 0, ql * K_BLOCK * MT);
                    cb_pop_front(CB_W8, K_BLOCK);
                }
                tile_regs_commit();
                if (g > 0) {
                    cb_pop_front(CB_PART, MT);
                }
                const uint32_t dst_cb = (g == 0) ? CB_PART : ((j < 2) ? CB_QK : CB_O8);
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
    cb_pop_front(CB_S16, 3);

    // Compute packed [sum(Q^2), sum(K^2)] from CB_QK[0..2*MT-1] -> CB_O32[0..MT-1] using strictly TRISC->TRISC CB_SUM!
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
        for (uint32_t r = 0; r < MT; ++r) {
            pack_to(r, CB_SUM, half * MT + r);
        }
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
    for (uint32_t r = 0; r < MT; ++r) {
        transpose_dest<true, true>(r);
    }
    tile_regs_commit();
    cb_pop_front(CB_SUM, 2 * MT);
    cb_reserve_back(CB_O32, MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < MT; ++r) {
        pack_to(r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_O32, MT);
}

// Apply full-width RMSNorm(3072) on Q & K -> send to peer -> apply exact [even|odd] 3D RoPE -> Q_BUF & K_cache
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

    // Phase 1: Q_norm, K_norm -> BOTH CB_O16 (for BRISC peer send) AND CB_SS (local self)!
    constexpr uint32_t RBLK_P = (MT >= 2) ? 2 : 1;
    cb_reserve_back(CB_O16, 2 * MT);
    cb_reserve_back(CB_SS, 2 * MT);
    for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t r0 = 0; r0 < MT; r0 += RBLK_P) {
            tile_regs_acquire();
            load(CB_S16, half, 2 * RBLK_P);  // w_norm_q1_scaled (0) or w_norm_k1 (1)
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

    // Phase 2: Wait for peer half in CB_PEER, apply self * cos + peer * sin_signed -> Q (CB_O16) & bfp8 K (CB_O8)!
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
            for (uint32_t i = 0; i < RBLK_P; ++i) {
                pack_to(i, out_cb, r0 + i);
            }
            tile_regs_release();
        }
    }
    cb_push_back(CB_O16, MT);
    cb_push_back(CB_O8, MT);
    cb_pop_front(CB_SS, 2 * MT);
    cb_pop_front(CB_PEER, 2 * MT);
    cb_pop_front(CB_S16, n16);
}

// ------------------------------------------------------------------ Online Streaming FlashAttention (K_ATTN1, bfp8 KV!)
LVA_HOT void flash_chunk_online(uint32_t n_cur, uint32_t act_mask_bits, bool first_chunk, uint32_t ss_addr) {
    cb_wait_front(CB_KV8, KV8_SLOT_T);
    cb_point(CB_SS, ss_addr, n_cur, T16);
    cb_reserve_back(CB_SS, n_cur);

    // 1. S[0..n_cur-1] = Q @ K^T (+ CST_ACT_MSK only on action tiles!)
    //    CB_KV8 layout: K[d, 0..n_cur-1] are n_cur CONTIGUOUS tiles at (d*2)*KV_CHUNK -> 4 block MOPs (8x less Q unpack)!
    tile_regs_acquire();
    reconfig_data_format(CB_KV8, CB_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE>(CB_Q, CB_KV8, 1, n_cur, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, CB_KV8, 1, n_cur, 1, 1)));
    for (uint32_t d = 0; d < HD_T; ++d) {
        UNPACK((llk_unpack_AB_matmul(CB_Q, CB_KV8, d, (d * 2u) * KV_CHUNK, n_cur, 1, 1)));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE>(0, n_cur, 1)));
    }
    if (act_mask_bits) {
        mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_CONST);
        for (uint32_t i = 0; i < n_cur; ++i) {
            if (act_mask_bits & (1u << i)) {
                mm_f<MathFidelity::LoFi>(CB_CONST, CB_CONST, CST_IDENT, CST_ACT_MSK, i);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n_cur; ++i) {
        pack_to(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n_cur);
    cb_wait_front(CB_SS, n_cur);

    // 2. m_cur = row_max(S) -> CB_M[0]
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n_cur; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);

    // Broadcast m_cur across all 32 cols into CB_MACC (if first) or CB_MCUR[0] (if not first)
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

    // 3. P[i] = exp(S[i] - m_cur) -> CB_SS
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
    for (uint32_t i = 0; i < n_cur; ++i) {
        pack_to(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n_cur);
    cb_wait_front(CB_SS, n_cur);
    cb_pop_front(CB_M, 1);

    // 4. Fused sum_row(P) + online rescaling (eliminates l_cur pack/unpack + 1 acquire per chunk!)
    if (first_chunk) {
        cb_reserve_back(CB_LACC, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::LoFi>(CB_SS, CB_CONST);
        for (uint32_t i = 0; i < n_cur; ++i) {
            mm_f<MathFidelity::LoFi>(CB_SS, CB_CONST, i, CST_ONES, 0);
        }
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
        for (uint32_t i = 0; i < n_cur; ++i) {
            mm_f<MathFidelity::LoFi>(CB_SS, CB_CONST, i, CST_ONES, 0);  // DST[0] = l_cur
        }
        reconfig_data_format_srca(CB_MACC);
        copy_init(CB_MACC);
        copy_tile(CB_MACC, 0, 1);  // DST[1] = m_acc
        copy_init(CB_MCUR);
        copy_tile(CB_MCUR, 0, 2);  // DST[2] = m_cur
        copy_init(CB_LACC);
        copy_tile(CB_LACC, 0, 6);  // DST[6] = l_acc
        binary_max_tile_init();
        binary_max_tile(1, 2, 3);  // DST[3] = m_new
        sub_binary_tile_init();
        sub_binary_tile(1, 3, 4);  // DST[4] = m_acc - m_new
        sub_binary_tile(2, 3, 5);  // DST[5] = m_cur - m_new
        exp_tile_init<true>();
        exp_tile<true>(4);         // DST[4] = alpha
        exp_tile<true>(5);         // DST[5] = beta
        mul_binary_tile_init();
        mul_binary_tile(6, 4, 6);  // l_acc * alpha
        mul_binary_tile(0, 5, 0);  // l_cur * beta
        add_binary_tile_init();
        add_binary_tile(6, 0, 6);  // DST[6] = l_new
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

    // 5. Fused O = P @ V (4-tile strided block MOP: 4x less P unpack!) + O_acc rescaling (ZERO CB_OCUR!)
    if (!first_chunk) {
        cb_wait_front(CB_OACC, HD_T);
        cb_wait_front(CB_MCUR, 2);
    }
    tile_regs_acquire();
    reconfig_data_format(CB_KV8, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE>(CB_SS, CB_KV8, 0, HD_T, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_KV8, 0, HD_T, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_KV8, 2u * KV_CHUNK)));
    for (uint32_t i = 0; i < n_cur; ++i) {
        UNPACK((llk_unpack_AB_matmul(CB_SS, CB_KV8, i, KV_CHUNK + i, HD_T, 1, 1)));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE>(0, HD_T, 1)));
    }
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_KV8, 1)));
    if (!first_chunk) {
        reconfig_data_format_srca(CB_MCUR);
        copy_init(CB_MCUR);
        copy_tile(CB_MCUR, 1, 4);  // beta
        mul_binary_tile_init();
        for (uint32_t d = 0; d < HD_T; ++d) mul_binary_tile(d, 4, d);  // O_cur * beta
        copy_init(CB_MCUR);
        copy_tile(CB_MCUR, 0, 4);  // alpha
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
    for (uint32_t d = 0; d < HD_T; ++d) {
        pack_tile<true>(d, CB_OACC, d);
    }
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
        for (uint32_t cl = 0; cl < ATTN_CFG_LOOP; ++cl) {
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
            for (uint32_t d = 0; d < HD_T; ++d) {
                pack_tile<true>(d, CB_O8, d);
            }
            tile_regs_release();
            cb_push_back(CB_O8, HD_T);
        }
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
            // Non-leader split: emit [O_acc(0..3), m_acc(4), l_acc(5)] -> CB_O32 (BRISC sends to leader!)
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
            // Leader split (s == 0): merge incoming non-leader splits from CB_S32, then finalize!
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
                    load(CB_S32, base + 4u, 1);  // m_s
                    fmax(0, 1, 2);               // m_new
                    fsub(0, 2, 3);
                    fexp(3);                     // alpha
                    fsub(1, 2, 4);
                    fexp(4);                     // beta
                    load(CB_LACC, 0, 5);
                    fmul(5, 3, 5);
                    load(CB_S32, base + 5u, 6);  // l_s
                    fmul(6, 4, 6);
                    fadd(5, 6, 5);               // l_new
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
                    load(CB_MCUR, 0, 6);  // alpha
                    load(CB_MCUR, 1, 7);  // beta
                    for (uint32_t d = 0; d < HD_T; ++d) {
                        load(CB_OACC, d, d);
                        fmul(d, 6, d);
                        load(CB_S32, base + d, 4);  // O_s[d]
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
    constexpr uint32_t KV_V = TXT_KV_TILES * HD_T;          // 8
    constexpr uint32_t KV_MSK = 2 * TXT_KV_TILES * HD_T;    // 16

    cb_point(CB_Q, o.a[OA_Q], HD_T, T16);
    cb_point(CB_KV, o.a[OA_KV], TXT_SLOT_T, T16);
    cb_point(CB_SS, o.a[OA_SS], TXT_KV_TILES, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_OCUR, o.a[OA_OCUR], HD_T, T32);
    cb_point(CB_MCUR, o.a[OA_MCUR], 2, T32);
    cb_point(CB_O8, o.a[OA_O8], HD_T, T8);

    for (uint32_t cl = 0; cl < ATTN_CFG_LOOP; ++cl) {
        cb_wait_front(CB_Q, HD_T);
        cb_wait_front(CB_KV, TXT_SLOT_T);

        // 1. S[0..1] = Q @ K_txt^T (4 strided block MOPs) + TXT_MASK (LoFi!)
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
        for (uint32_t i = 0; i < TXT_KV_TILES; ++i) {
            mm_f<MathFidelity::LoFi>(CB_CONST, CB_KV, CST_IDENT, KV_MSK + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < TXT_KV_TILES; ++i) {
            pack_to(i, CB_SS, i);
        }
        tile_regs_release();
        cb_push_back(CB_SS, TXT_KV_TILES);
        cb_wait_front(CB_SS, TXT_KV_TILES);

        // 2. m = row_max(S)
        reconfig_data_format(CB_SS, CB_CONST);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
        cb_reserve_back(CB_M, 1);
        tile_regs_acquire();
        for (uint32_t i = 0; i < TXT_KV_TILES; ++i) {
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
        for (uint32_t i = 0; i < TXT_KV_TILES; ++i) {
            pack_to(i, CB_SS, i);
        }
        tile_regs_release();
        cb_push_back(CB_SS, TXT_KV_TILES);
        cb_wait_front(CB_SS, TXT_KV_TILES);
        cb_pop_front(CB_M, 1);

        // 4. l = sum_row(P) -> CB_MCUR[0]
        cb_reserve_back(CB_MCUR, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::LoFi>(CB_SS, CB_CONST);
        for (uint32_t i = 0; i < TXT_KV_TILES; ++i) {
            mm_f<MathFidelity::LoFi>(CB_SS, CB_CONST, i, CST_ONES, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_MCUR, 0);
        tile_regs_release();
        cb_push_back(CB_MCUR, 1);

        // 5. O = P @ V (2 block MOPs!) -> CB_OCUR[0..3]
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
        for (uint32_t d = 0; d < HD_T; ++d) {
            pack_to(d, CB_OCUR, d);
        }
        tile_regs_release();
        cb_push_back(CB_OCUR, HD_T);
        cb_pop_front(CB_SS, TXT_KV_TILES);
        cb_pop_front(CB_KV, TXT_SLOT_T);
        cb_pop_front(CB_Q, HD_T);

        // 6. O_final = O * recip(l) -> CB_O8[0..3]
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
}

// Unified K-outer 1-col output projection + gated/ungated residual update + LN stats -> CB_O32
// Handles K_O1 (gated row 2), K_O2 (ungated), K_FF2 (gated row 5, 28 K-blocks)!
LVA_OS void run_proj_res(const TOp& o, uint32_t act_base) {
    const uint32_t is_first = o.arg0;
    const bool has_gate = (o.kind != K_O2);
    const uint32_t n16 = has_gate ? 2u : 1u;
    const uint32_t k_gate = (o.kind == K_O1) ? 2u : 5u;
    const uint32_t n_kb = (o.kind == K_FF2) ? N_KB_F : N_KB_D;

    cb_point(CB_ACT, act_base, ACT_SLOTS * K_BLOCK * MT, T8);
    cb_point(CB_W8, o.a[OA_W], W_SLOTS * K_BLOCK, T8);
    cb_point(CB_S16, o.a[OA_S16], n16, T16);
    cb_point(CB_TMP, o.a[OA_TMP], MT, T32);
    cb_point(CB_O32, o.a[OA_O32], MT, T32);

    cb_wait_front(CB_S16, n16);

    // 1. Accumulate full K-outer matmul + bias in DST[0..MT-1], pack to CB_TMP!
    tile_regs_acquire();
    reconfig_data_format_srca(CB_S16);
    copy_init(CB_S16);
    for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, 0, r);
    mm_col_init<MT, true>(CB_ACT, CB_W8, K_BLOCK);
    for (uint32_t q = 0; q < n_kb; ++q) {
        cb_wait_front(CB_ACT, K_BLOCK * MT);
        cb_wait_front(CB_W8, K_BLOCK);
        mm_col_step<MT, true>(CB_ACT, CB_W8, K_BLOCK);
        cb_pop_front(CB_ACT, K_BLOCK * MT);
        cb_pop_front(CB_W8, K_BLOCK);
    }
    tile_regs_commit();
    cb_reserve_back(CB_TMP, MT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_TMP);
    for (uint32_t r = 0; r < MT; ++r) pack_tile<true>(r, CB_TMP, r);
    tile_regs_release();
    cb_push_back(CB_TMP, MT);

    // 2+3 FUSED: Update permanent residual CB_XRES (x_new = x_old + tmp * gate) AND emit [x_new, x_new^2] -> CB_SUM!
    cb_wait_front(CB_TMP, MT);
    cb_wait_front(CB_XRES, MT);
    cb_point(CB_SUM, o.a[OA_PART], 2 * MT, T32);
    cb_reserve_back(CB_XRES, MT);
    cb_reserve_back(CB_SUM, 2 * MT);
    constexpr uint32_t RBLK_R = (MT >= 2) ? 2 : 1;
    for (uint32_t r0 = 0; r0 < MT; r0 += RBLK_R) {
        const uint32_t cg0 = has_gate ? mod_cst_tile(k_gate, r0, is_first) : 0u;
        const bool same_g = (RBLK_R == 1) || (!has_gate) || (mod_cst_tile(k_gate, r0 + 1u, is_first) == cg0);
        tile_regs_acquire();
        if (has_gate) {
            mm_init_f<MathFidelity::HiFi2>(CB_CONST, CB_S16);
            mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, cg0, 1, 2 * RBLK_R);
            if (!same_g) {
                mm_f<MathFidelity::HiFi2>(CB_CONST, CB_S16, mod_cst_tile(k_gate, r0 + 1u, is_first), 1, 2 * RBLK_R + 1u);
            }
        }
        reconfig_data_format_srca(CB_XRES);
        copy_init(CB_XRES);
        for (uint32_t i = 0; i < RBLK_R; ++i) copy_tile(CB_XRES, r0 + i, i);
        copy_init(CB_TMP);
        for (uint32_t i = 0; i < RBLK_R; ++i) copy_tile(CB_TMP, r0 + i, RBLK_R + i);
        if (has_gate) {
            mul_binary_tile_init();
            for (uint32_t i = 0; i < RBLK_R; ++i) {
                mul_binary_tile(RBLK_R + i, same_g ? (2 * RBLK_R) : (2 * RBLK_R + i), RBLK_R + i);
            }
        }
        add_binary_tile_init();
        for (uint32_t i = 0; i < RBLK_R; ++i) add_binary_tile(i, RBLK_R + i, i);  // DST[i] = x_new
        mul_binary_tile_init();
        for (uint32_t i = 0; i < RBLK_R; ++i) mul_binary_tile(i, i, RBLK_R + i);  // DST[RBLK_R+i] = x_new^2
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_XRES);
        for (uint32_t i = 0; i < RBLK_R; ++i) {
            pack_tile<true>(i, CB_XRES, r0 + i);
            pack_tile<true>(i, CB_SUM, r0 + i);
            pack_tile<true>(RBLK_R + i, CB_SUM, MT + r0 + i);
        }
        tile_regs_release();
    }
    cb_pop_front(CB_XRES, MT);
    cb_push_back(CB_XRES, MT);
    cb_pop_front(CB_TMP, MT);
    cb_pop_front(CB_S16, n16);
    cb_push_back(CB_SUM, 2 * MT);
    cb_wait_front(CB_SUM, 2 * MT);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST);
    for (uint32_t r = 0; r < MT; ++r) {
        mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, r, CST_L0, r);
        mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, MT + r, CST_L1, r);
    }
    transpose_dest_init<true, true>();
    for (uint32_t r = 0; r < MT; ++r) {
        transpose_dest<true, true>(r);
    }
    tile_regs_commit();
    cb_pop_front(CB_SUM, 2 * MT);
    cb_reserve_back(CB_O32, MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < MT; ++r) {
        pack_to(r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_O32, MT);
}

// K-outer 1-col folded Q2 -> save Q2 in CB_QK[0..MT-1], emit [sum(Q2^2)] -> CB_O32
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
    for (uint32_t r = 0; r < MT; ++r) {
        pack_to(r, CB_QK, r);
    }
    tile_regs_release();
    cb_push_back(CB_QK, MT);
    cb_wait_front(CB_QK, MT);

    // Pack Q2^2 into strictly TRISC->TRISC CB_SUM (reusing upper half of CB_QK = ff_base + MT*T32!) then sum_col -> CB_O32
    cb_point(CB_SUM, ff_base + MT * T32, MT, T32);
    tile_regs_acquire();
    for (uint32_t r = 0; r < MT; ++r) {
        load(CB_QK, r, r);
        fmul(r, r, r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_SUM, MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < MT; ++r) {
        pack_to(r, CB_SUM, r);
    }
    tile_regs_release();
    cb_push_back(CB_SUM, MT);
    cb_wait_front(CB_SUM, MT);

    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST);
    for (uint32_t r = 0; r < MT; ++r) {
        mm_f<MathFidelity::HiFi4>(CB_SUM, CB_CONST, r, CST_L0, r);
    }
    transpose_dest_init<true, true>();
    for (uint32_t r = 0; r < MT; ++r) {
        transpose_dest<true, true>(r);
    }
    tile_regs_commit();
    cb_pop_front(CB_SUM, MT);
    cb_reserve_back(CB_O32, MT);
    tile_regs_wait();
    for (uint32_t r = 0; r < MT; ++r) {
        pack_to(r, CB_O32, r);
    }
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
        for (uint32_t i = 0; i < RBLK_Q; ++i) {
            pack_to(i, CB_O16, r0 + i);
        }
        tile_regs_release();
    }
    cb_push_back(CB_O16, MT);
    cb_pop_front(CB_QK, MT);
    cb_pop_front(CB_STAT_MC, MT);
    cb_pop_front(CB_S16, 1);
}

// K-outer 4..5-col FF1 + fast degree-9 Horner GELU-tanh -> local CB_FF!
LVA_OS void run_ff1(const TOp& o, uint32_t act_base, uint32_t ff_base) {
    const uint32_t nc = o.arg0;
    cb_point(CB_ACT, act_base, ACT_SLOTS * K_BLOCK * MT, T8);
    cb_point(CB_W8, o.a[OA_W], W_SLOTS * K_BLOCK, T8);
    cb_point(CB_S16, o.a[OA_S16], nc, T16);
    cb_point(CB_FF, ff_base, 5 * MT, T8);

    cb_wait_front(CB_S16, nc);
    if constexpr (MT == 1) {
        // Zero-spill fast path: keep all nc <= 5 accumulators live in DST across all 6 K-blocks!
        tile_regs_acquire();
        reconfig_data_format_srca(CB_S16);
        copy_init(CB_S16);
        for (uint32_t j = 0; j < nc; ++j) copy_tile(CB_S16, j, j);
        mm_col_init<1, true>(CB_ACT, CB_W8, K_BLOCK);
        for (uint32_t q = 0; q < N_KB_D; ++q) {
            cb_wait_front(CB_ACT, K_BLOCK);
            for (uint32_t j = 0; j < nc; ++j) {
                cb_wait_front(CB_W8, K_BLOCK);
                mm_col_step<1, true>(CB_ACT, CB_W8, K_BLOCK, j);
                cb_pop_front(CB_W8, K_BLOCK);
            }
            cb_pop_front(CB_ACT, K_BLOCK);
        }
        fast_gelu_init();
        for (uint32_t j = 0; j < nc; ++j) {
            fast_gelu(j);
        }
        tile_regs_commit();
        cb_reserve_back(CB_FF, nc);
        tile_regs_wait();
        for (uint32_t j = 0; j < nc; ++j) {
            pack_to(j, CB_FF, j);
        }
        tile_regs_release();
        cb_push_back(CB_FF, nc);
    } else if constexpr (MT > 2) {
        // 3-KB grouped path (MT == 8): holds all 3 K-blocks in CB_ACT simultaneously -> 1 spill/col instead of 5!
        cb_point(CB_PART, o.a[OA_PART], 5 * MT, T32);
        for (uint32_t g = 0; g < 2u; ++g) {
            for (uint32_t j = 0; j < nc; ++j) {
                if (g > 0) {
                    cb_wait_front(CB_PART, MT);
                }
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
                    if (j == 0) {
                        cb_wait_front(CB_ACT, (ql + 1u) * K_BLOCK * MT);
                    }
                    cb_wait_front(CB_W8, K_BLOCK);
                    mm_col_step<MT, true>(CB_ACT, CB_W8, K_BLOCK, 0, ql * K_BLOCK * MT);
                    cb_pop_front(CB_W8, K_BLOCK);
                }
                if (g == 1u) {
                    fast_gelu_init();
                    for (uint32_t r = 0; r < MT; ++r) fast_gelu(r);
                }
                tile_regs_commit();
                if (g > 0) {
                    cb_pop_front(CB_PART, MT);
                }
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
    } else {
        cb_point(CB_PART, o.a[OA_PART], 2 * 5 * MT, T32);
        for (uint32_t q = 0; q < N_KB_D; ++q) {
            cb_wait_front(CB_ACT, K_BLOCK * MT);
            for (uint32_t j = 0; j < nc; ++j) {
                cb_wait_front(CB_W8, K_BLOCK);
                if (q > 0) {
                    cb_wait_front(CB_PART, MT);
                }
                tile_regs_acquire();
                if (q == 0) {
                    reconfig_data_format_srca(CB_S16);
                    copy_init(CB_S16);
                    for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_S16, j, r);
                } else {
                    reconfig_data_format_srca(CB_PART);
                    copy_init(CB_PART);
                    for (uint32_t r = 0; r < MT; ++r) copy_tile(CB_PART, r, r);
                }
                mm_col_acc<MT, true>(CB_ACT, CB_W8, K_BLOCK);
                if (q + 1 == N_KB_D) {
                    fast_gelu_init();
                    for (uint32_t r = 0; r < MT; ++r) {
                        fast_gelu(r);
                    }
                }
                tile_regs_commit();
                cb_pop_front(CB_W8, K_BLOCK);
                if (q > 0) {
                    cb_pop_front(CB_PART, MT);
                }
                if (q + 1 < N_KB_D) {
                    cb_reserve_back(CB_PART, MT);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_PART);
                    for (uint32_t r = 0; r < MT; ++r) pack_tile<true>(r, CB_PART, r);
                    tile_regs_release();
                    cb_push_back(CB_PART, MT);
                } else {
                    cb_reserve_back(CB_FF, MT);
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_FF);
                    for (uint32_t r = 0; r < MT; ++r) pack_tile<true>(r, CB_FF, r);
                    tile_regs_release();
                    cb_push_back(CB_FF, MT);
                }
            }
            cb_pop_front(CB_ACT, K_BLOCK * MT);
        }
    }
    cb_pop_front(CB_S16, nc);
}

// K-outer proj_out / action_proj_out + CFG + FlowMatch Euler step + conditioning/action mask -> CB_O32!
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

    // 1. v_pred[0..MT-1] = x_fin @ W_out + b_out -> CB_TMP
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
    for (uint32_t r = 0; r < MT; ++r) {
        pack_to(r, CB_TMP, r);
    }
    tile_regs_release();
    cb_push_back(CB_TMP, MT);
    cb_wait_front(CB_TMP, MT);

    // 2. CFG + Euler update x_next = x_cur + delta * v_cfg (+ conditioning / action mask) -> CB_O32[0..MT_S-1]
    cb_reserve_back(CB_O32, MT_S);
    for (uint32_t r = 0; r < MT_S; ++r) {
        tile_regs_acquire();
        load(CB_S32, r, 0);  // x_cur[r]
        if (!ACTION_MODE && is_first && r == 0) {
            // Frame 0 stays pinned to init_latent!
        } else {
            load(CB_TMP, r, 1);  // v_pos[r]
            if constexpr (B_CFG == 2) {
                fscale(1, g_pos_bits);
                load(CB_TMP, MT_S + r, 2);  // v_neg[r]
                fscale(2, g_neg_bits);
                fadd(1, 2, 1);  // v_cfg = g_pos * v_pos + g_neg * v_neg
            }
            fscale(1, delta_bits);
            fadd(0, 1, 0);  // x_next = x_cur + delta * v_cfg
            if constexpr (ACTION_MODE != 0) {
                load(CB_S16, 1, 3);  // ACT_MASK (zeros frame-0 when is_first, pad rows, unused channels!)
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
    const uint32_t act_base = cbase(CB_ACT);
    const uint32_t xloc_base = cbase(CB_XLOC);
    const uint32_t ff_base = cbase(CB_FF);
    const uint32_t stat_mc_base = cbase(CB_STAT_MC);

    TOp o;
    bool had_in = false;
    while (true) {
        read_opd(o);
        if (o.kind == K_DONE) {
            break;
        }
        switch (o.kind) {
            case K_IN: had_in = true; run_in(o); break;
            case K_NORM: run_norm(o, xloc_base, stat_mc_base); break;
            case K_QKV1: run_qkv1(o, act_base, ff_base); break;
            case K_QK_ROPE: run_qk_rope(o, ff_base, stat_mc_base); break;
            case K_ATTN1: run_attn1(o); break;
            case K_O1:
            case K_O2:
            case K_FF2: run_proj_res(o, act_base); break;
            case K_Q2: run_q2(o, act_base, ff_base); break;
            case K_Q2_NORM: run_q2_norm(o, ff_base, stat_mc_base); break;
            case K_ATTN2: run_attn2(o); break;
            case K_FF1: run_ff1(o, act_base, ff_base); break;
            case K_OUT: run_out(o, act_base); break;
            case K_REDUCE_L1: run_reduce_l1(o); break;
            case K_HUB_STAT: run_hub_stat_clean(o); break;
            default: break;
        }
    }
    // Drain permanent CB_XRES on owners so Metal trace replay starts 100% clean!
    if (lin < D_T && had_in) {
        cb_wait_front(CB_XRES, MT);
        cb_pop_front(CB_XRES, MT);
    }
    cb_pop_front(CB_CONST, CST_N);
}
