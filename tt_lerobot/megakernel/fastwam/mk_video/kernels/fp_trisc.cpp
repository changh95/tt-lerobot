// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (FASTWAM_VIDEO_PREFILL) TRISC — v3 Register-Resident 1-Sync MF_SINGLE + Zero-CB_PART FFN.2 + Streaming IN0:
//   - OP_MM Case A MF_SINGLE (sao/caq/cao, np<=5): ALL np tiles in DST[0..4] in 1 sync + streaming IN0 + W_SLOTS=12!
//   - OP_MM Case B FFN.2 (K_t=448, np<=5): ZERO CB_PART! ALL np tiles in DST[0..4] across ALL 28 q-steps in 1 sync!
//   - OP_MM Case A col_w=2 (sa_qkv, ffn0, M=5): streaming IN0 on p=0 + W_SLOTS=6 + HiFi2!
//   - OP_NORM: overlapped CB_S16 wait + HiFi2 bit-exact mul_acc & CST_ONES reduce + 4-tile batched Step 3!
//   - OP_ATTN: hoisted SDPA + ct_dim=4 block matmul for P @ V!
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
#include "api/compute/transpose_dest.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "fp_defs.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void fw_gelu_fast() {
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
inline void fw_gelu_fast_init() {}
}  // namespace ckernel::sfpu
#endif

using namespace fw;
using namespace fp;

namespace {

constexpr uint32_t NORM_EPS = get_compile_time_arg_val(CT_EPS);
constexpr uint32_t INV_D = get_compile_time_arg_val(CT_INV_D);

#ifdef FW_MM_FID
constexpr MathFidelity MM_FID = static_cast<MathFidelity>(FW_MM_FID);
#else
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#endif
#ifdef FW_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(FW_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

ALWI void fast_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::fw_gelu_fast_init)); }
ALWI void fast_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, fw_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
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

ALWI void load_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}
ALWI void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    load_init(cb);
    copy_tile(cb, tile, dst);
}
ALWI void fmul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
ALWI void fadd(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
ALWI void fsub(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
ALWI void fscale(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); mul_unary_tile(a, bits); }
ALWI void faddc(uint32_t a, uint32_t bits) { binop_with_scalar_tile_init(); add_unary_tile(a, bits); }
ALWI void frsqrt(uint32_t a) { rsqrt_tile_init(); rsqrt_tile(a); }
ALWI void frecip(uint32_t a) { recip_tile_init(); recip_tile(a); }
ALWI void pack_to(uint32_t dst, uint32_t cb, uint32_t idx) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(dst, cb, idx);
}

struct TOp {
    uint32_t kind, flags, kt, np, a0, a1, A;
};

FW_OS void read_opd(TOp& o) {
    cb_wait_front(CB_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_N; ++i) f[i] = read_tile_value(CB_OPD, 0, i);
    cb_pop_front(CB_OPD, 1);
}

// ------------------------------------------------------------------ OP_INIT_X
FW_HOT void run_init_x(const TOp& o) {
    cb_point(CB_X16, o.A + NM_X16, 4, T16);
    cb_point(CB_O32, o.A + NM_O32, 4, T32);
    cb_wait_front(CB_X16, 4);
    cb_reserve_back(CB_O32, 4);
    tile_regs_acquire();
    load_init(CB_X16);
    for (uint32_t i = 0; i < 4; ++i) copy_tile(CB_X16, i, i);
    tile_regs_commit();
    cb_pop_front(CB_X16, 4);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O32);
    for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, CB_O32, i);
    tile_regs_release();
    cb_push_back(CB_O32, 4);
}

// ------------------------------------------------------------------ OP_MM
FW_HOT void run_mm(const TOp& o) {
    if (o.np == 0) return;
    const bool largek = (o.flags & MF_LARGEK) != 0;
    const bool wbf16 = (o.flags & MF_WBF16) != 0;
    const bool single = (o.flags & MF_SINGLE) != 0;
    const uint32_t col_w = single ? 1 : 2;
    const bool do_gelu = (o.flags & MF_GELU) != 0;
    const bool has_bias = (o.flags & MF_HAS_BIAS) != 0;
    const bool has_res = (o.flags & (MF_RES_ADD | MF_RES_GATE)) != 0;
    const bool has_gate = (o.flags & MF_RES_GATE) != 0;
    const uint32_t piece = (o.kt < PIECE) ? o.kt : PIECE;
    const uint32_t nq = o.kt / piece;
    const uint32_t wcb = wbf16 ? CB_W16 : CB_W8;
    const uint32_t wt_bytes = wbf16 ? T16 : T8;
    const uint32_t w_slots = mm_w_slots(largek, wbf16, single);
    const uint32_t pt = col_w * piece;

    if (!largek) {
        cb_point(CB_IN0, o.A + MMA_IN0, o.kt, T16);
        cb_point(wcb, o.A + MMA_W, w_slots * pt, wt_bytes);

        if (single) {
            // Case A MF_SINGLE (sao/caq/cao, o.np <= 5): 2 + (o.np-2) pipelined DST groups -> zero epilogue loops & overlapped DRAM drain!
            const uint32_t s16_tot = (has_bias ? o.np : 0) + (has_gate ? o.np : 0);
            if (s16_tot > 0) cb_point(CB_S16, o.A + MMA_S16, s16_tot, T16);
            if (has_res) cb_point(CB_S32, o.A + MMA_S32, o.np, T32);
            const uint32_t ocb = has_res ? CB_O32 : CB_O16;
            if (has_res) cb_point(CB_O32, o.A + MMA_O32, 6, T32);
            else cb_point(CB_O16, o.A + MMA_O16, 6, T16);

            const uint32_t n0 = (o.np > 2) ? 2 : o.np;
            for (uint32_t pass = 0; pass < 2; ++pass) {
                const uint32_t p_lo = (pass == 0) ? 0 : n0;
                const uint32_t p_cnt = (pass == 0) ? n0 : (o.np - n0);
                if (p_cnt == 0) break;

                tile_regs_acquire();
                reconfig_data_format(wcb, CB_IN0);
                MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, wcb, 0, 1, 1)));
                UNPACK((llk_unpack_AB_matmul_init(CB_IN0, wcb, 0, 1, 1, piece)));
                for (uint32_t j = 0; j < p_cnt; ++j) {
                    for (uint32_t q = 0; q < nq; ++q) {
                        if (pass == 0 && j == 0) cb_wait_front(CB_IN0, (q + 1) * piece);
                        cb_wait_front(wcb, piece);
                        const uint32_t in0_base = q * piece;
                        for (uint32_t k = 0; k < piece; ++k) {
                            UNPACK((llk_unpack_AB_matmul(CB_IN0, wcb, in0_base + k, k, 1, 1, piece)));
                            MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(j, 1, 1)));
                        }
                        cb_pop_front(wcb, piece);
                    }
                }
                if (pass == 0) {
                    if (s16_tot > 0) cb_wait_front(CB_S16, s16_tot);
                    if (has_res) cb_wait_front(CB_S32, o.np);
                }
                // DST[0..p_cnt-1] (p_cnt <= 3) holds accumulators; DST[3..3+p_cnt-1] (up to DST[5]) holds hoisted batch!
                uint32_t s16_off = 0;
                if (has_bias) {
                    load_init(CB_S16);
                    for (uint32_t j = 0; j < p_cnt; ++j) copy_tile(CB_S16, p_lo + j, 3 + j);
                    add_binary_tile_init();
                    for (uint32_t j = 0; j < p_cnt; ++j) add_binary_tile(j, 3 + j, j);
                    s16_off += o.np;
                }
                if (do_gelu) {
                    fast_gelu_init();
                    for (uint32_t j = 0; j < p_cnt; ++j) fast_gelu(j);
                }
                if (has_gate) {
                    load_init(CB_S16);
                    for (uint32_t j = 0; j < p_cnt; ++j) copy_tile(CB_S16, s16_off + p_lo + j, 3 + j);
                    mul_binary_tile_init();
                    for (uint32_t j = 0; j < p_cnt; ++j) mul_binary_tile(j, 3 + j, j);
                }
                if (has_res) {
                    load_init(CB_S32);
                    for (uint32_t j = 0; j < p_cnt; ++j) copy_tile(CB_S32, p_lo + j, 3 + j);
                    add_binary_tile_init();
                    for (uint32_t j = 0; j < p_cnt; ++j) add_binary_tile(j, 3 + j, j);
                }
                tile_regs_commit();
                cb_reserve_back(ocb, p_cnt);
                tile_regs_wait();
                pack_reconfig_data_format(ocb);
                for (uint32_t j = 0; j < p_cnt; ++j) pack_tile<true>(j, ocb, j);
                tile_regs_release();
                cb_push_back(ocb, p_cnt);
            }
            if (s16_tot > 0) cb_pop_front(CB_S16, s16_tot);
            if (has_res) cb_pop_front(CB_S32, o.np);
            cb_pop_front(CB_IN0, o.kt);
        } else {
            // Case A col_w = 2 (sa_qkv, ffn0, M=5 ops): streaming IN0 on p=0 + 4x-buffered outputs!
            const uint32_t s16_n = (has_bias ? 2 : 0) + (has_gate ? 2 : 0);
            if (s16_n > 0) cb_point(CB_S16, o.A + MMA_S16, 2 * s16_n, T16);
            if (has_res) cb_point(CB_S32, o.A + MMA_S32, 4, T32);
            if (has_res) cb_point(CB_O32, o.A + MMA_O32, 8, T32);
            else cb_point(CB_O16, o.A + MMA_O16, 8, T16);

            for (uint32_t p = 0; p < o.np; ++p) {
                tile_regs_acquire();
                reconfig_data_format(wcb, CB_IN0);
                MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, wcb, 0, 2, 1)));
                UNPACK((llk_unpack_AB_matmul_init(CB_IN0, wcb, 0, 2, 1, piece)));
                for (uint32_t q = 0; q < nq; ++q) {
                    if (p == 0) cb_wait_front(CB_IN0, (q + 1) * piece);
                    cb_wait_front(wcb, pt);
                    const uint32_t in0_base = q * piece;
                    for (uint32_t k = 0; k < piece; ++k) {
                        UNPACK((llk_unpack_AB_matmul(CB_IN0, wcb, in0_base + k, 2 * k, 2, 1, piece)));
                        MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(0, 2, 1)));
                    }
                    cb_pop_front(wcb, pt);
                }
                if (s16_n > 0) cb_wait_front(CB_S16, s16_n);
                if (has_res) cb_wait_front(CB_S32, 2);
                uint32_t s16_idx = 0;
                if (has_bias) {
                    load_init(CB_S16);
                    copy_tile(CB_S16, 0, 2);
                    copy_tile(CB_S16, 1, 3);
                    add_binary_tile_init();
                    add_binary_tile(0, 2, 0);
                    add_binary_tile(1, 3, 1);
                    s16_idx += 2;
                }
                if (do_gelu) {
                    fast_gelu_init();
                    fast_gelu(0);
                    fast_gelu(1);
                }
                if (has_gate) {
                    load_init(CB_S16);
                    copy_tile(CB_S16, s16_idx + 0, 2);
                    copy_tile(CB_S16, s16_idx + 1, 3);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 2, 0);
                    mul_binary_tile(1, 3, 1);
                }
                if (has_res) {
                    load_init(CB_S32);
                    copy_tile(CB_S32, 0, 2);
                    copy_tile(CB_S32, 1, 3);
                    add_binary_tile_init();
                    add_binary_tile(0, 2, 0);
                    add_binary_tile(1, 3, 1);
                }
                tile_regs_commit();
                if (s16_n > 0) cb_pop_front(CB_S16, s16_n);
                if (has_res) cb_pop_front(CB_S32, 2);

                const uint32_t ocb = has_res ? CB_O32 : CB_O16;
                cb_reserve_back(ocb, 2);
                tile_regs_wait();
                pack_reconfig_data_format(ocb);
                pack_tile<true>(0, ocb, 0);
                pack_tile<true>(1, ocb, 1);
                tile_regs_release();
                cb_push_back(ocb, 2);
            }
            cb_pop_front(CB_IN0, o.kt);
        }
    } else {
        // Case B (FFN.2, K_t = 448, nt_out = col_w * o.np <= 6): ZERO CB_PART!
        // ALL nt_out <= 6 FP32 accumulators stay resident in DST[0..5] across ALL 28 q-steps in ONE sync!
        const uint32_t nt_out = col_w * o.np;
        cb_point(CB_IN0, o.A + MMB_IN0, IN0_SLOTS * piece, T16);
        cb_point(wcb, o.A + MMB_W, w_slots * pt, wt_bytes);
        cb_point(CB_S16, o.A + MMB_S16, 2 * nt_out, T16);
        cb_point(CB_S32, o.A + MMB_S32, nt_out, T32);
        cb_point(CB_O32, o.A + MMB_O32, nt_out, T32);

        tile_regs_acquire();
        reconfig_data_format(wcb, CB_IN0);
        MATH((llk_math_matmul_init<MM_FID, MM_THROTTLE>(CB_IN0, wcb, 0, col_w, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, wcb, 0, col_w, 1, piece)));
        for (uint32_t q = 0; q < nq; ++q) {
            cb_wait_front(CB_IN0, piece);
            for (uint32_t p = 0; p < o.np; ++p) {
                cb_wait_front(wcb, pt);
                const uint32_t dst0 = col_w * p;
                for (uint32_t k = 0; k < piece; ++k) {
                    UNPACK((llk_unpack_AB_matmul(CB_IN0, wcb, k, col_w * k, col_w, 1, piece)));
                    MATH((llk_math_matmul<MM_FID, MM_THROTTLE>(dst0, col_w, 1)));
                }
                cb_pop_front(wcb, pt);
            }
            cb_pop_front(CB_IN0, piece);
        }

        // Epilogue on DST[0..nt_out-1] (nt_out <= 6), using DST[6..7] as col_w-tile scratch!
        cb_wait_front(CB_S16, 2 * nt_out);
        cb_wait_front(CB_S32, nt_out);
        for (uint32_t p = 0; p < o.np; ++p) {
            const uint32_t d = col_w * p;
            load_init(CB_S16);
            for (uint32_t j = 0; j < col_w; ++j) copy_tile(CB_S16, d + j, 6 + j);
            add_binary_tile_init();
            for (uint32_t j = 0; j < col_w; ++j) add_binary_tile(d + j, 6 + j, d + j);
            load_init(CB_S16);
            for (uint32_t j = 0; j < col_w; ++j) copy_tile(CB_S16, nt_out + d + j, 6 + j);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < col_w; ++j) mul_binary_tile(d + j, 6 + j, d + j);
            load_init(CB_S32);
            for (uint32_t j = 0; j < col_w; ++j) copy_tile(CB_S32, d + j, 6 + j);
            add_binary_tile_init();
            for (uint32_t j = 0; j < col_w; ++j) add_binary_tile(d + j, 6 + j, d + j);
        }
        tile_regs_commit();
        cb_pop_front(CB_S16, 2 * nt_out);
        cb_pop_front(CB_S32, nt_out);

        cb_reserve_back(CB_O32, nt_out);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t p = 0; p < nt_out; ++p) pack_tile<true>(p, CB_O32, p);
        tile_regs_release();
        cb_push_back(CB_O32, nt_out);
    }
}

// ------------------------------------------------------------------ OP_NORM (Overlapped CB_S16 + HiFi2 CST_ONES!)
FW_HOT void run_norm(const TOp& o) {
    const bool is_rms = (o.flags & NF_RMS) != 0;
    const bool is_rope = (o.flags & NF_ROPE) != 0;
    const bool in_fp32 = (o.flags & NF_IN_FP32) != 0;
    const bool is_aff = (o.flags & NF_AFFINE) != 0;
    const uint32_t tg = o.np;       // 4 or 6
    const bool is_leader = (o.a0 != 0);
    const uint32_t n_stat = is_rms ? 1 : 2;
    const uint32_t s16_cnt = tg + (is_aff ? tg : 0) + (is_rope ? 4 : 0);

    const uint32_t xcb = in_fp32 ? CB_X32 : CB_X16;
    if (in_fp32) cb_point(CB_X32, o.A + NM_X32, tg, T32);
    else cb_point(CB_X16, o.A + NM_X16, tg, T16);
    cb_point(CB_S16, o.A + NM_S16, s16_cnt, T16);
    cb_point(CB_PF, o.A + NM_PF, n_stat, T32);
    cb_point(CB_O32, o.A + NM_O32, n_stat, T32);
    cb_point(CB_MR, o.A + NM_MR, n_stat, T32);
    cb_point(CB_O16, o.A + NM_O16, tg, T16);

    // Wait ONLY CB_X here — CB_S16 streams asynchronously via trid=2 during Step 1 + leader reduce!
    cb_wait_front(xcb, tg);

    // 1) Local partial sums across tg tiles -> CB_PF -> row-reduce + transpose_dest -> CB_O32 (128B/256B row 0!)
    cb_reserve_back(CB_PF, n_stat);
    tile_regs_acquire();
    if (is_rms && !in_fp32) {
        mul_acc_init(CB_X16, CB_X16);
        for (uint32_t i = 0; i < tg; ++i) mul_acc(CB_X16, CB_X16, i, i, 0);
    } else {
        load_init(xcb);
        if (is_rms) {
            copy_tile(xcb, 0, 2);
            fmul(2, 2, 0);
            for (uint32_t i = 1; i < tg; ++i) {
                load(xcb, i, 2);
                fmul(2, 2, 3);
                fadd(0, 3, 0);
            }
        } else {
            copy_tile(xcb, 0, 0);
            fmul(0, 0, 1);
            for (uint32_t i = 1; i < tg; ++i) {
                load(xcb, i, 2);
                fmul(2, 2, 3);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                add_binary_tile(1, 3, 1);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_PF);
    for (uint32_t s = 0; s < n_stat; ++s) pack_tile<true>(s, CB_PF, s);
    tile_regs_release();
    cb_push_back(CB_PF, n_stat);

    cb_wait_front(CB_PF, n_stat);
    cb_reserve_back(CB_O32, n_stat);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
    for (uint32_t s = 0; s < n_stat; ++s) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, s, CST_ONES, s);
    transpose_dest_init<true, true>();
    for (uint32_t s = 0; s < n_stat; ++s) transpose_dest<true, true>(s);
    tile_regs_commit();
    cb_pop_front(CB_PF, n_stat);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O32);
    for (uint32_t s = 0; s < n_stat; ++s) pack_tile<true>(s, CB_O32, s);
    tile_regs_release();
    cb_push_back(CB_O32, n_stat);

    // 2) Leader: ONLY 1 or 2 FPU MMs (CST_ONES @ CB_STAT[0..n_stat-1]) + fused mu/rstd + transpose_dest in 1 sync!
    if (is_leader) {
        cb_point(CB_STAT, o.A + NM_STAT, n_stat, T32);
        cb_wait_front(CB_STAT, n_stat);
        cb_reserve_back(CB_O32, n_stat);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT);
        for (uint32_t s = 0; s < n_stat; ++s) mm_f<MathFidelity::HiFi4>(CB_CONST, CB_STAT, CST_ONES, s, s);
        if (is_rms) {
            fscale(0, INV_D);
            faddc(0, NORM_EPS);
            frsqrt(0);
            transpose_dest_init<true, true>();
            transpose_dest<true, true>(0);
        } else {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_D);
            mul_unary_tile(1, INV_D);
            fmul(0, 0, 2);
            fsub(1, 2, 1);
            faddc(1, NORM_EPS);
            frsqrt(1);
            transpose_dest_init<true, true>();
            transpose_dest<true, true>(0);
            transpose_dest<true, true>(1);
        }
        tile_regs_commit();
        cb_pop_front(CB_STAT, n_stat);
        tile_regs_wait();
        pack_reconfig_data_format(CB_O32);
        for (uint32_t s = 0; s < n_stat; ++s) pack_tile<true>(s, CB_O32, s);
        tile_regs_release();
        cb_push_back(CB_O32, n_stat);
    }

    // 3) Batched normalization (+ optional 3D RoPE) -> CB_O16[0..tg-1]!
    cb_wait_front(CB_MR, n_stat);
    cb_wait_front(CB_S16, s16_cnt);
    cb_reserve_back(CB_O16, tg);
    if (is_rope) {
        for (uint32_t j = 0; j < 2; ++j) {
            tile_regs_acquire();
            load_init(xcb);
            copy_tile(xcb, j, 0);
            copy_tile(xcb, j + 2, 1);
            load(CB_MR, 0, 2);
            load_init(CB_S16);
            copy_tile(CB_S16, j, 3);
            copy_tile(CB_S16, j + 2, 4);
            copy_tile(CB_S16, 4 + j, 5);
            copy_tile(CB_S16, 6 + j, 6);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(0, 3, 0);
            mul_binary_tile(1, 2, 1);
            mul_binary_tile(1, 4, 1);
            mul_binary_tile(0, 5, 2);
            mul_binary_tile(1, 6, 3);
            mul_binary_tile(0, 6, 4);
            mul_binary_tile(1, 5, 7);
            fsub(2, 3, 2);
            fadd(4, 7, 4);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_O16);
            pack_tile<true>(2, CB_O16, j);
            pack_tile<true>(4, CB_O16, j + 2);
            tile_regs_release();
        }
    } else if (is_rms) {
        tile_regs_acquire();
        load_init(xcb);
        for (uint32_t i = 0; i < tg; ++i) copy_tile(xcb, i, i);
        load(CB_MR, 0, 6);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < tg; ++i) mul_binary_tile(i, 6, i);
        if (tg <= 4) {
            // DST[4..7] are free -> batch ALL 4 norm_w loads & muls in ONE init!
            load_init(CB_S16);
            for (uint32_t i = 0; i < tg; ++i) copy_tile(CB_S16, i, 4 + i);
            mul_binary_tile_init();
            for (uint32_t i = 0; i < tg; ++i) mul_binary_tile(i, 4 + i, i);
        } else {
            // tg == 6: 2 tiles at a time in DST[6..7]!
            for (uint32_t i = 0; i < tg; i += 2) {
                load_init(CB_S16);
                copy_tile(CB_S16, i, 6);
                copy_tile(CB_S16, i + 1, 7);
                mul_binary_tile_init();
                mul_binary_tile(i, 6, i);
                mul_binary_tile(i + 1, 7, i + 1);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t i = 0; i < tg; ++i) pack_tile<true>(i, CB_O16, i);
        tile_regs_release();
    } else {
        // LayerNorm (tg == 4): DST[4..7] free after sub/mul -> batch ALL 4 scale & ALL 4 shift!
        tile_regs_acquire();
        load_init(xcb);
        for (uint32_t i = 0; i < tg; ++i) copy_tile(xcb, i, i);
        load_init(CB_MR);
        copy_tile(CB_MR, 0, 4);
        copy_tile(CB_MR, 1, 5);
        sub_binary_tile_init();
        for (uint32_t i = 0; i < tg; ++i) sub_binary_tile(i, 4, i);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < tg; ++i) mul_binary_tile(i, 5, i);
        load_init(CB_S16);
        for (uint32_t i = 0; i < tg; ++i) copy_tile(CB_S16, i, 4 + i);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < tg; ++i) mul_binary_tile(i, 4 + i, i);
        load_init(CB_S16);
        for (uint32_t i = 0; i < tg; ++i) copy_tile(CB_S16, tg + i, 4 + i);
        add_binary_tile_init();
        for (uint32_t i = 0; i < tg; ++i) add_binary_tile(i, 4 + i, i);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_O16);
        for (uint32_t i = 0; i < tg; ++i) pack_tile<true>(i, CB_O16, i);
        tile_regs_release();
    }
    cb_push_back(CB_O16, tg);
    cb_pop_front(CB_MR, n_stat);
    cb_pop_front(CB_S16, s16_cnt);
    cb_pop_front(xcb, tg);
}

// ------------------------------------------------------------------ OP_ATTN (Hoisted SDPA + ct_dim=4 P@V!)
FW_HOT void run_attn(const TOp& o) {
    const uint32_t kv_mt = o.a0;
    cb_point(CB_Q, o.A + AT_Q, 4, T16);
    cb_point(CB_K, o.A + AT_K, kv_mt * 4, T16);
    cb_point(CB_V, o.A + AT_V, kv_mt * 4, T16);
    cb_point(CB_SC, o.A + AT_SC, kv_mt, T16);
    cb_point(CB_M, o.A + AT_M, 1, T16);
    cb_point(CB_MF, o.A + AT_MF, 1, T32);
    cb_point(CB_PF, o.A + AT_PF, kv_mt, T32);
    cb_point(CB_MSK, o.A + AT_MSK, 1, T16);
    cb_point(CB_O16, o.A + AT_O16, 4, T16);

    cb_wait_front(CB_Q, 4);
    cb_wait_front(CB_K, kv_mt * 4);
    cb_wait_front(CB_MSK, 1);

    // 1) Scores
    cb_reserve_back(CB_SC, kv_mt);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, CB_K, 1);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) {
        for (uint32_t d = 0; d < 4; ++d) mm_f<ATT_FID>(CB_Q, CB_K, d, kt * 4 + d, kt);
    }
    load(CB_MSK, 0, 7);
    fadd(kv_mt - 1, 7, kv_mt - 1);
    tile_regs_commit();
    cb_pop_front(CB_Q, 4);
    cb_pop_front(CB_K, kv_mt * 4);
    cb_pop_front(CB_MSK, 1);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SC);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) pack_tile<true>(kt, CB_SC, kt);
    tile_regs_release();
    cb_push_back(CB_SC, kv_mt);

    // 2) Row max -> broadcast col 0 -> CB_MF
    cb_wait_front(CB_SC, kv_mt);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_SC, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, CB_M);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(CB_SC, CB_CONST, kt, CST_ONES, 0);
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
    mm_f<MathFidelity::HiFi4>(CB_M, CB_CONST, 0, CST_E0, 0);
    tile_regs_commit();
    cb_pop_front(CB_M, 1);
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    // 3) P_u = exp(S - m) (hoisted!)
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_PF, kv_mt);
    tile_regs_acquire();
    load(CB_MF, 0, 7);
    load_init(CB_SC);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) copy_tile(CB_SC, kt, kt);
    sub_binary_tile_init();
    for (uint32_t kt = 0; kt < kv_mt; ++kt) sub_binary_tile(kt, 7, kt);
    exp_tile_init<false>();
    for (uint32_t kt = 0; kt < kv_mt; ++kt) exp_tile<false>(kt);
    tile_regs_commit();
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_SC, kv_mt);
    tile_regs_wait();
    pack_reconfig_data_format(CB_PF);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) pack_tile<true>(kt, CB_PF, kt);
    tile_regs_release();
    cb_push_back(CB_PF, kv_mt);

    // 4) inv_l
    cb_wait_front(CB_PF, kv_mt);
    cb_reserve_back(CB_MF, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_PF, CB_CONST);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) mm_f<MathFidelity::HiFi4>(CB_PF, CB_CONST, kt, CST_ONES, 0);
    frecip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MF, 0);
    tile_regs_release();
    cb_push_back(CB_MF, 1);

    // 5) P = P_u * inv_l (hoisted!)
    cb_wait_front(CB_MF, 1);
    cb_reserve_back(CB_SC, kv_mt);
    tile_regs_acquire();
    load(CB_MF, 0, 7);
    load_init(CB_PF);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) copy_tile(CB_PF, kt, kt);
    mul_binary_tile_init();
    for (uint32_t kt = 0; kt < kv_mt; ++kt) mul_binary_tile(kt, 7, kt);
    tile_regs_commit();
    cb_pop_front(CB_MF, 1);
    cb_pop_front(CB_PF, kv_mt);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SC);
    for (uint32_t kt = 0; kt < kv_mt; ++kt) pack_tile<true>(kt, CB_SC, kt);
    tile_regs_release();
    cb_push_back(CB_SC, kv_mt);

    // 6) O[0..3] = P @ V (ct_dim = 4 block matmul!)
    cb_wait_front(CB_SC, kv_mt);
    cb_wait_front(CB_V, kv_mt * 4);
    cb_reserve_back(CB_O16, 4);
    tile_regs_acquire();
    reconfig_data_format(CB_V, CB_SC);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE>(CB_SC, CB_V, 0, 4, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SC, CB_V, 0, 4, 1, kv_mt)));
    for (uint32_t kt = 0; kt < kv_mt; ++kt) {
        UNPACK((llk_unpack_AB_matmul(CB_SC, CB_V, kt, kt * 4, 4, 1, kv_mt)));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE>(0, 4, 1)));
    }
    tile_regs_commit();
    cb_pop_front(CB_V, kv_mt * 4);
    cb_pop_front(CB_SC, kv_mt);
    tile_regs_wait();
    pack_reconfig_data_format(CB_O16);
    for (uint32_t d = 0; d < 4; ++d) pack_tile<true>(d, CB_O16, d);
    tile_regs_release();
    cb_push_back(CB_O16, 4);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_IN0, CB_W8, CB_O16);
    cb_wait_front(CB_CONST, CST_N);

    while (true) {
        TOp o;
        read_opd(o);
        if (o.kind == OP_DONE) break;
        switch (o.kind) {
            case OP_INIT_X: run_init_x(o); break;
            case OP_MM:     run_mm(o); break;
            case OP_NORM:   run_norm(o); break;
            case OP_ATTN:   run_attn(o); break;
            default: break;
        }
    }
}
