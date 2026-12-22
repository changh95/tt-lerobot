// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (DM05_EXPERT) TRISC:
//   - Permanent L1 residual CB_XRES + CB_TMP (zero DRAM traffic for residual/post-norm!)
//   - AdaRMSNorm (s1, sh, gw from precomputed MOD_TAB) + Hub rstd reduction
//   - Fused QKV + QK-Norm + Sliding/Full RoPE on 16 head cores
//   - Streaming double-buffered KV FlashAttention over Prefix + Suffix
//   - GeGLU (fast degree-9 Horner GELU-tanh) + 2-way K-split Down + Euler step update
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
#include "de_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void de_gelu_fast() {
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
inline void de_gelu_fast_init() {}
}  // namespace ckernel::sfpu
#endif

using namespace dm05;
using namespace de;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t RT = get_compile_time_arg_val(CT_RT);
constexpr uint32_t EPS_E = get_compile_time_arg_val(CT_EPS_E);
constexpr uint32_t INV_ED = get_compile_time_arg_val(CT_INV_ED);
constexpr uint32_t INV_HD = get_compile_time_arg_val(CT_INV_HD);

#ifdef DM05_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(DM05_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi3;
#endif
#ifdef DM05_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(DM05_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi3;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::de_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, de_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

template <uint32_t CT_DIM>
DM_NOINL void mm_block(uint32_t in0, uint32_t wcb, uint32_t kt) {
    reconfig_data_format(wcb, in0);
    MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(in0, wcb, 0, CT_DIM, RT)));
    UNPACK((llk_unpack_AB_matmul_init(in0, wcb, 0, CT_DIM, RT, kt)));
    for (uint32_t k = 0; k < kt; ++k) {
        UNPACK((llk_unpack_AB_matmul(in0, wcb, k, CT_DIM * k, CT_DIM, RT, kt)));
        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, CT_DIM, RT)));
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

DM_NOINL void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}
DM_NOINL void fmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o);
}
DM_NOINL void fadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o);
}
DM_NOINL void fsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o);
}
DM_NOINL void fmax(uint32_t a, uint32_t b, uint32_t o) {
    binary_max_tile_init();
    binary_max_tile(a, b, o);
}
DM_NOINL void fexp(uint32_t a) {
    exp_tile_init<false>();
    exp_tile<false>(a);
}
DM_NOINL void frecip(uint32_t a) {
    recip_tile_init();
    recip_tile(a);
}
DM_NOINL void fscale(uint32_t a, uint32_t bits) {
    binop_with_scalar_tile_init();
    mul_unary_tile(a, bits);
}
DM_NOINL void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, layer, step, arg0, arg1;
    uint32_t a[OA_N];
};

DM_OS void read_opd(TOp& o) {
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

DM_HOT void run_hub_rstd(const TOp& o) {
    cb_point(CB_STAT, o.a[OA_STAT], E_D * RT, T32);
    cb_point(CB_O32, o.a[OA_O32], RT, T32);
    cb_wait_front(CB_STAT, E_D * RT);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST);
    for (uint32_t n = 0; n < E_D; ++n) {
        for (uint32_t r = 0; r < RT; ++r) {
            mm_f<MathFidelity::HiFi4>(CB_STAT, CB_CONST, n * RT + r, CST_ONES, r);
        }
    }
    for (uint32_t r = 0; r < RT; ++r) {
        fscale(r, INV_ED);
    }
    binop_with_scalar_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        add_unary_tile(r, EPS_E);
    }
    rsqrt_tile_init();
    for (uint32_t r = 0; r < RT; ++r) {
        rsqrt_tile(r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_O32, RT);
    cb_pop_front(CB_STAT, E_D * RT);
}

DM_OS void run_in(const TOp& o) {
    const uint32_t icb = (o.step == 0) ? CB_X32 : CB_IN0;
    if (o.step == 0) {
        cb_point(CB_X32, o.a[OA_X32], RT, T32);
    } else {
        cb_point(CB_IN0, o.a[OA_IN0], RT, T16);
    }
    cb_point(CB_W16, o.a[OA_W], 1, T16);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O32, o.a[OA_O32], RT, T32);

    cb_wait_front(icb, RT);
    cb_wait_front(CB_W16, 1);
    cb_wait_front(CB_S16, 1);
    if (o.arg1) {
        cb_wait_front(CB_XRES, RT);
        cb_pop_front(CB_XRES, RT);
    }
    tile_regs_acquire();
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_S16, 0, r);
    }
    mm_block<1>(icb, CB_W16, 1);
    for (uint32_t r = 0; r < RT; ++r) {
        fmul(r, r, RT + r);  // x^2
    }
    tile_regs_commit();
    cb_reserve_back(CB_XRES, RT);
    cb_reserve_back(CB_O32, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_XRES, r);
        pack_to(RT + r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_push_back(CB_O32, RT);
    cb_pop_front(icb, RT);
    cb_pop_front(CB_W16, 1);
    cb_pop_front(CB_S16, 1);
}

// AdaRMSNorm: xn = CB_XRES * CB_RSTD * s1 + sh (peeks CB_XRES without popping!)
DM_OS void run_adanorm(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], 2, T16);
    cb_point(CB_O16, o.a[OA_O16], RT, T16);
    cb_wait_front(CB_XRES, RT);
    cb_wait_front(CB_RSTD, RT);
    cb_wait_front(CB_S16, 2);

    tile_regs_acquire();
    load(CB_S16, 0, 5);  // s1 = 1 + scale
    load(CB_S16, 1, 6);  // sh = shift
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_XRES, r, r);
        load(CB_RSTD, r, 4);
        fmul(r, 4, r);
        fmul(r, 5, r);
        fadd(r, 6, r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O16, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_O16, r);
    }
    tile_regs_release();
    cb_push_back(CB_O16, RT);
    cb_pop_front(CB_RSTD, RT);
    cb_pop_front(CB_S16, 2);
}

// Fused QKV + QK-Norm + Sliding/Full RoPE on 16 head cores!
DM_OS void run_qkv(const TOp& o) {
    const uint32_t h = o.arg0;
    const bool is_qk = (h < E_HQ + E_HKV);
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W8, o.a[OA_W], 4 * 2 * E_D, T8);
    cb_point(CB_O16, o.a[OA_O16], 4 * RT, T16);
    if (is_qk) {
        cb_point(CB_HEAD, o.a[OA_HEAD], E_HD * RT, T16);
        cb_point(CB_S16, o.a[OA_S16], E_HD + 2 * RT * E_HD, T16);
        cb_point(CB_D, o.a[OA_D], 2, T32);
        cb_point(CB_SCR, o.a[OA_SCR], 2, T32);
    }

    cb_wait_front(CB_IN0, RT * E_D);
    const uint32_t mm_dst = is_qk ? CB_HEAD : CB_O16;
    for (uint32_t p = 0; p < 4; ++p) {
        cb_wait_front(CB_W8, 2 * E_D);
        tile_regs_acquire();
        mm_block<2>(CB_IN0, CB_W8, E_D);
        tile_regs_commit();
        cb_pop_front(CB_W8, 2 * E_D);
        cb_reserve_back(mm_dst, 2 * RT);
        tile_regs_wait();
        for (uint32_t i = 0; i < 2 * RT; ++i) {
            pack_to(i, mm_dst, i);
        }
        tile_regs_release();
        cb_push_back(mm_dst, 2 * RT);
    }
    cb_pop_front(CB_IN0, RT * E_D);

    if (is_qk) {
        const uint32_t n16 = E_HD + 2 * RT * E_HD;
        cb_wait_front(CB_HEAD, E_HD * RT);
        cb_wait_front(CB_S16, n16);
        auto hidx = [](uint32_t r, uint32_t d) -> uint32_t { return (d >> 1) * (2 * RT) + 2 * r + (d & 1u); };

        for (uint32_t r = 0; r < RT; ++r) {
            // 1. Sum of squares over 8 HD tiles -> CB_D[0]
            tile_regs_acquire();
            mul_acc_init(CB_HEAD, CB_HEAD);
            for (uint32_t d = 0; d < E_HD; ++d) {
                const uint32_t idx = hidx(r, d);
                mul_acc(CB_HEAD, CB_HEAD, idx, idx, 0);
            }
            tile_regs_commit();
            cb_reserve_back(CB_D, 1);
            tile_regs_wait();
            pack_to(0, CB_D, 0);
            tile_regs_release();
            cb_push_back(CB_D, 1);
            cb_wait_front(CB_D, 1);

            // 2. rstd -> CB_SCR[0]
            tile_regs_acquire();
            mm_init_f<MathFidelity::HiFi4>(CB_D, CB_CONST);
            mm_f<MathFidelity::HiFi4>(CB_D, CB_CONST, 0, CST_ONES, 0);
            fscale(0, INV_HD);
            binop_with_scalar_tile_init();
            add_unary_tile(0, EPS_E);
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

            // 3. Apply rstd * w + split-half RoPE for pairs (d, d+4)
            const uint32_t cos_base = E_HD + r * E_HD;
            const uint32_t sin_base = E_HD + (RT + r) * E_HD;
            for (uint32_t d = 0; d < 4; ++d) {
                const uint32_t ia = hidx(r, d);
                const uint32_t ib = hidx(r, d + 4);
                tile_regs_acquire();
                fpu_mul_init(CB_HEAD, CB_SCR);
                fpu_mul(CB_HEAD, CB_SCR, ia, 0, 0);
                fpu_mul(CB_HEAD, CB_SCR, ib, 0, 1);
                load(CB_S16, d, 6);
                fmul(0, 6, 0);
                load(CB_S16, d + 4, 6);
                fmul(1, 6, 1);

                load(CB_S16, sin_base + d, 6);
                fmul(1, 6, 6);
                load(CB_S16, cos_base + d + 4, 7);
                fmul(1, 7, 1);
                load(CB_S16, sin_base + d + 4, 7);
                fmul(0, 7, 7);
                fadd(1, 7, 1);
                load(CB_S16, cos_base + d, 7);
                fmul(0, 7, 0);
                fadd(0, 6, 0);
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
        cb_pop_front(CB_HEAD, E_HD * RT);
        cb_pop_front(CB_S16, n16);
    }
}

// Streaming KV FlashAttention part over current CB_KV slot (K at 0..n*8-1, V at 64..64+n*8-1)
DM_HOT void flash_part_stream(uint32_t t0, uint32_t n, uint32_t ss_addr) {
    constexpr uint32_t KV_V = KV_CHUNK * E_HD;  // 64
    cb_wait_front(CB_KV, KV_SLOT_T);
    cb_point(CB_SS, ss_addr, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_KV, 1);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_Q, CB_KV, d, i * E_HD + d, i);
        }
    }
    mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_CONST, CB_MSK, CST_IDENT, t0 + i, i);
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
    exp_tile_init<false>();
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        exp_tile<false>(i);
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

    cb_reserve_back(CB_OP, E_HD);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SS, CB_KV);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<ATT_FID>(CB_SS, CB_KV, i, KV_V + i * E_HD + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_OP, d);
    }
    tile_regs_release();
    cb_push_back(CB_OP, E_HD);
    cb_pop_front(CB_SS, n);
    cb_pop_front(CB_KV, KV_SLOT_T);
}

DM_HOT void merge_parts(uint32_t np) {
    cb_wait_front(CB_OP, np * E_HD);
    cb_wait_front(CB_PM, np);
    cb_wait_front(CB_PL, np);
    cb_reserve_back(CB_D, np);
    tile_regs_acquire();
    load(CB_PM, 0, 0);
    for (uint32_t i = 1; i < np; ++i) {
        load(CB_PM, i, 1);
        fmax(0, 1, 0);
    }
    for (uint32_t i = 0; i < np; ++i) {
        load(CB_PM, i, 1 + i);
        fsub(1 + i, 0, 1 + i);
        fexp(1 + i);
    }
    load(CB_PL, 0, 0);
    fmul(0, 1, 0);
    for (uint32_t i = 1; i < np; ++i) {
        load(CB_PL, i, 7);
        fmul(7, 1 + i, 7);
        fadd(0, 7, 0);
    }
    frecip(0);
    for (uint32_t i = 0; i < np; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    load(CB_CONST, CST_IDENT, 0);
    for (uint32_t i = 0; i < np; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < np; ++i) {
        pack_to(1 + i, CB_D, i);
    }
    tile_regs_release();
    cb_push_back(CB_D, np);
    cb_wait_front(CB_D, np);

    cb_reserve_back(CB_O16, E_HD);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_D, CB_OP);
    for (uint32_t i = 0; i < np; ++i) {
        for (uint32_t d = 0; d < E_HD; ++d) {
            mm_f<MathFidelity::HiFi4>(CB_D, CB_OP, i, i * E_HD + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < E_HD; ++d) {
        pack_to(d, CB_O16, d);
    }
    tile_regs_release();
    cb_push_back(CB_O16, E_HD);
    cb_pop_front(CB_D, np);
    cb_pop_front(CB_OP, np * E_HD);
    cb_pop_front(CB_PM, np);
    cb_pop_front(CB_PL, np);
}

DM_OS void run_attn(const TOp& o) {
    constexpr uint32_t NKT = PT + RT;
    constexpr uint32_t NP = ceil_div(NKT, KV_CHUNK);
    cb_point(CB_Q, o.a[OA_Q], E_HD, T16);
    cb_point(CB_KV, o.a[OA_KV], 2 * KV_SLOT_T, T16);
    cb_point(CB_MSK, o.a[OA_MSK], NKT, T16);
    cb_point(CB_SS, o.a[OA_SS], KV_CHUNK, T16);
    cb_point(CB_M, o.a[OA_M], 1, T16);
    cb_point(CB_PL, o.a[OA_PL], 2 * NP, T32);
    cb_point(CB_OP, o.a[OA_OP], 2 * NP * E_HD, T16);
    cb_point(CB_PM, o.a[OA_PM], 2 * NP, T16);
    cb_point(CB_D, o.a[OA_D], NP, T32);
    cb_point(CB_O16, o.a[OA_O16], E_HD, T16);

    cb_wait_front(CB_Q, E_HD);
    cb_wait_front(CB_MSK, NKT);
    for (uint32_t t0 = 0; t0 < NKT; t0 += KV_CHUNK) {
        const uint32_t n = (NKT - t0 < KV_CHUNK) ? (NKT - t0) : KV_CHUNK;
        flash_part_stream(t0, n, o.a[OA_SS]);
    }
    merge_parts(NP);
    cb_pop_front(CB_Q, E_HD);
    cb_pop_front(CB_MSK, NKT);
}

DM_OS void run_o(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_NQ, T16);
    cb_point(CB_W8, o.a[OA_W], E_NQ, T8);
    cb_point(CB_O32, o.a[OA_O32], RT, T32);
    cb_wait_front(CB_IN0, RT * E_NQ);
    cb_wait_front(CB_W8, E_NQ);
    tile_regs_acquire();
    mm_block<1>(CB_IN0, CB_W8, E_NQ);
    for (uint32_t r = 0; r < RT; ++r) {
        fmul(r, r, RT + r);  // o_out^2
    }
    tile_regs_commit();
    cb_reserve_back(CB_TMP, RT);
    cb_reserve_back(CB_O32, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_TMP, r);
        pack_to(RT + r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_TMP, RT);
    cb_push_back(CB_O32, RT);
    cb_pop_front(CB_IN0, RT * E_NQ);
    cb_pop_front(CB_W8, E_NQ);
}

DM_OS void run_res_add(const TOp& o) {
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_O32, o.a[OA_O32], RT, T32);
    cb_wait_front(CB_XRES, RT);
    cb_wait_front(CB_TMP, RT);
    cb_wait_front(CB_RSTD, RT);
    cb_wait_front(CB_S16, 1);

    tile_regs_acquire();
    load(CB_S16, 0, 6);  // gw = (1 + post_ln_w) * gate
    for (uint32_t r = 0; r < RT; ++r) {
        load(CB_XRES, r, r);
        load(CB_TMP, r, 4);
        load(CB_RSTD, r, 5);
        fmul(4, 5, 4);
        fmul(4, 6, 4);
        fadd(r, 4, r);
        fmul(r, r, RT + r);  // X_E_new^2
    }
    tile_regs_commit();
    cb_pop_front(CB_XRES, RT);
    cb_pop_front(CB_TMP, RT);
    cb_pop_front(CB_RSTD, RT);
    cb_pop_front(CB_S16, 1);

    cb_reserve_back(CB_XRES, RT);
    cb_reserve_back(CB_O32, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_XRES, r);
        pack_to(RT + r, CB_O32, r);
    }
    tile_regs_release();
    cb_push_back(CB_XRES, RT);
    cb_push_back(CB_O32, RT);
}

DM_OS void run_gu(const TOp& o) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W8, o.a[OA_W], 2 * 2 * E_D, T8);
    cb_point(CB_O16, o.a[OA_O16], 2 * RT, T16);
    cb_wait_front(CB_IN0, RT * E_D);
    for (uint32_t j = 0; j < 2; ++j) {
        cb_wait_front(CB_W8, 2 * E_D);
        tile_regs_acquire();
        mm_block<2>(CB_IN0, CB_W8, E_D);
        fast_gelu_init();
        for (uint32_t r = 0; r < RT; ++r) {
            fast_gelu(2 * r + 1);
        }
        for (uint32_t r = 0; r < RT; ++r) {
            fmul(2 * r, 2 * r + 1, 2 * r);
        }
        tile_regs_commit();
        cb_pop_front(CB_W8, 2 * E_D);
        cb_reserve_back(CB_O16, RT);
        tile_regs_wait();
        for (uint32_t r = 0; r < RT; ++r) {
            pack_to(2 * r, CB_O16, r);
        }
        tile_regs_release();
        cb_push_back(CB_O16, RT);
    }
    cb_pop_front(CB_IN0, RT * E_D);
}

DM_OS void run_down(const TOp& o) {
    const uint32_t kg = o.arg0;
    cb_point(CB_IN0, o.a[OA_IN0], RT * DOWN_K, T16);
    cb_point(CB_W8, o.a[OA_W], DOWN_K, T8);
    cb_point(CB_O32, o.a[OA_O32], RT, T32);
    cb_wait_front(CB_IN0, RT * DOWN_K);
    cb_wait_front(CB_W8, DOWN_K);
    if (kg == 0) {
        cb_point(CB_PART, o.a[OA_PART], (DOWN_KG - 1) * RT, T32);
    }
    tile_regs_acquire();
    mm_block<1>(CB_IN0, CB_W8, DOWN_K);
    if (kg == 0) {
        cb_wait_front(CB_PART, (DOWN_KG - 1) * RT);
        for (uint32_t p = 0; p < DOWN_KG - 1; ++p) {
            for (uint32_t r = 0; r < RT; ++r) {
                load(CB_PART, p * RT + r, 7);
                fadd(r, 7, r);
            }
        }
        for (uint32_t r = 0; r < RT; ++r) {
            fmul(r, r, RT + r);  // mlp_out^2
        }
        tile_regs_commit();
        cb_pop_front(CB_PART, (DOWN_KG - 1) * RT);
        cb_reserve_back(CB_TMP, RT);
        cb_reserve_back(CB_O32, RT);
        tile_regs_wait();
        for (uint32_t r = 0; r < RT; ++r) {
            pack_to(r, CB_TMP, r);
            pack_to(RT + r, CB_O32, r);
        }
        tile_regs_release();
        cb_push_back(CB_TMP, RT);
        cb_push_back(CB_O32, RT);
    } else {
        tile_regs_commit();
        cb_reserve_back(CB_O32, RT);
        tile_regs_wait();
        for (uint32_t r = 0; r < RT; ++r) {
            pack_to(r, CB_O32, r);
        }
        tile_regs_release();
        cb_push_back(CB_O32, RT);
    }
    cb_pop_front(CB_IN0, RT * DOWN_K);
    cb_pop_front(CB_W8, DOWN_K);
}

DM_OS void run_out(const TOp& o, uint32_t dt_bits) {
    cb_point(CB_IN0, o.a[OA_IN0], RT * E_D, T16);
    cb_point(CB_W16, o.a[OA_W], E_D, T16);
    cb_point(CB_S16, o.a[OA_S16], 1, T16);
    cb_point(CB_S32, o.a[OA_S32], RT, T32);
    cb_point(CB_O32, o.a[OA_O32], RT, T32);
    cb_point(CB_O16, o.a[OA_O16], RT, T16);

    cb_wait_front(CB_IN0, RT * E_D);
    cb_wait_front(CB_W16, E_D);
    cb_wait_front(CB_S16, 1);
    cb_wait_front(CB_S32, RT);
    tile_regs_acquire();
    mm_block<1>(CB_IN0, CB_W16, E_D);
    load(CB_S16, 0, 7);
    for (uint32_t r = 0; r < RT; ++r) {
        fadd(r, 7, r);
        fscale(r, dt_bits);
        load(CB_S32, r, RT + r);
        fadd(r, RT + r, r);
    }
    tile_regs_commit();
    cb_reserve_back(CB_O32, RT);
    cb_reserve_back(CB_O16, RT);
    tile_regs_wait();
    for (uint32_t r = 0; r < RT; ++r) {
        pack_to(r, CB_O32, r);
        pack_to(r, CB_O16, r);
    }
    tile_regs_release();
    cb_push_back(CB_O32, RT);
    cb_push_back(CB_O16, RT);
    cb_pop_front(CB_IN0, RT * E_D);
    cb_pop_front(CB_W16, E_D);
    cb_pop_front(CB_S16, 1);
    cb_pop_front(CB_S32, RT);
}

}  // namespace

void kernel_main() {
    const uint32_t num_steps = get_common_arg_val<uint32_t>(C_NUM_STEPS);
    const uint32_t dt_bits = get_common_arg_val<uint32_t>(C_DT_BITS);
    const uint32_t lin = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N_BASE);
    TOp o;
    for (uint32_t step = 0; step < num_steps; ++step) {
        for (uint32_t op = 0; op < N_OPS_STEP; ++op) {
            read_opd(o);
            switch (o.kind) {
                case K_IN: run_in(o); break;
                case K_ADANORM: run_adanorm(o); break;
                case K_QKV: run_qkv(o); break;
                case K_ATTN: run_attn(o); break;
                case K_O: run_o(o); break;
                case K_RES_ADD: run_res_add(o); break;
                case K_GU: run_gu(o); break;
                case K_DOWN: run_down(o); break;
                case K_OUT: run_out(o, dt_bits); break;
                case K_HUB_RSTD: run_hub_rstd(o); break;
                default: break;
            }
        }
    }
    // Drain CB_XRES on owner cores so Metal trace replay starts clean!
    if (lin < E_D) {
        cb_wait_front(CB_XRES, RT);
        cb_pop_front(CB_XRES, RT);
    }
    cb_pop_front(CB_CONST, CST_N_BASE);
}
