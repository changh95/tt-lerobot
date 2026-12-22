// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0_fast Stage 3 (FAST_DECODE), TRISC:
//   Persistent 1-token 18L Gemma-2B arithmetic with fp32 DST accumulation and HiFi3 matmuls.
#include "../kernels_pe/pe_llk.hpp"
#include "dec_defs.hpp"
#include "internal/circular_buffer_interface.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void dec_calculate_gelu_fast() {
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
inline void dec_gelu_fast_init() {}
}  // namespace ckernel::sfpu
#endif

using namespace dec;
using pe_llk::fadd;
using pe_llk::fexp;
using pe_llk::fmax;
using pe_llk::fmul;
using pe_llk::frecip;
using pe_llk::fscale;
using pe_llk::fsub;
using pe_llk::load;
using pe_llk::mm_f;
using pe_llk::mm_init_f;
using pe_llk::pack_to;

namespace {

constexpr uint32_t EPS_BITS = get_compile_time_arg_val(DT_EPS);
constexpr uint32_t EMB_SCALE_BITS = get_compile_time_arg_val(DT_EMB_SCALE);
constexpr uint32_t ONE_OVER_2048 = 0x3A000000u;

#ifdef DEC_MM_FID
constexpr MathFidelity DEC_FID = static_cast<MathFidelity>(DEC_MM_FID);
#else
constexpr MathFidelity DEC_FID = MathFidelity::HiFi3;
#endif
#ifdef DEC_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(DEC_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi3;
#endif

ALWI void dec_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::dec_gelu_fast_init)); }
ALWI void dec_gelu(uint32_t idst) {
    MATH(
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dec_calculate_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}

#if defined(TRISC_MATH)
FORCE_INLINE void cb_reset_n(uint32_t, uint32_t, uint32_t) {}
#else
FORCE_INLINE void cb_reset_n(uint32_t cb, uint32_t pages, uint32_t page_bytes) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    const uint32_t base = i.fifo_limit - i.fifo_size;
    const uint32_t sz = (pages * page_bytes) >> cb_addr_shift;
    i.fifo_size = sz;
    i.fifo_limit = base + sz;
    i.fifo_rd_ptr = base;
    i.fifo_wr_ptr = base;
    i.fifo_num_pages = pages;
    i.fifo_page_size = page_bytes >> cb_addr_shift;
    i.fifo_wr_tile_ptr = 0;
}
#endif

FORCE_INLINE void prefix_chunk_range(uint32_t ptv, uint32_t ch, uint32_t& k0, uint32_t& nk) {
    const uint32_t q = ptv / N_PRE_CH;
    const uint32_t r = ptv % N_PRE_CH;
    k0 = ch * q + (ch < r ? ch : r);
    nk = q + (ch < r ? 1 : 0);
}

// ---------------------------------------------------------------- RMSNorm helpers
NOINL void rms_trisc(uint32_t role) {
    const bool is_main = (role & DR_MAIN) != 0;
    const bool is_col0 = (role & DR_MERGER) != 0;
    const bool is_hub = (role & DR_HUB) != 0;

    // 1. Owner: s_m = (x^2) @ ONES -> CB_S_OUT (1 fp32 tile)
    if (is_main) {
        cb_wait_front(CB_XRES, 1);
        tile_regs_acquire();
        load(CB_XRES, 0, 0);
        fmul(0, 0, 0);
        tile_regs_commit();
        cb_reserve_back(CB_SCR, 1);
        tile_regs_wait();
        pack_to(0, CB_SCR, 0);
        tile_regs_release();
        cb_push_back(CB_SCR, 1);

        cb_wait_front(CB_SCR, 1);
        tile_regs_acquire();
        mm_init_f<MathFidelity::HiFi4>(CB_SCR, CB_CONST);
        mm_f<MathFidelity::HiFi4>(CB_SCR, CB_CONST, 0, CONST_ONES, 0);
        tile_regs_commit();
        cb_pop_front(CB_SCR, 1);
        cb_reserve_back(CB_S_OUT, 1);
        tile_regs_wait();
        pack_to(0, CB_S_OUT, 0);
        tile_regs_release();
        cb_push_back(CB_S_OUT, 1);
    }

    // 2. Col leader (x, 0): sum 8 fp32 tiles from CB_SUM -> CB_S_OUT
    if (is_col0) {
        cb_wait_front(CB_SUM, 8);
        tile_regs_acquire();
        load(CB_SUM, 0, 0);
        for (uint32_t i = 1; i < 8; ++i) {
            load(CB_SUM, i, 1);
            fadd(0, 1, 0);
        }
        tile_regs_commit();
        cb_pop_front(CB_SUM, 8);
        cb_reserve_back(CB_S_OUT, 1);
        tile_regs_wait();
        pack_to(0, CB_S_OUT, 0);
        tile_regs_release();
        cb_push_back(CB_S_OUT, 1);
    }

    // 3. HUB: sum 8 col sums from CB_SUM -> r = rsqrt(sum/2048 + eps) -> CB_R
    if (is_hub) {
        cb_wait_front(CB_SUM, 8);
        tile_regs_acquire();
        load(CB_SUM, 0, 0);
        for (uint32_t i = 1; i < 8; ++i) {
            load(CB_SUM, i, 1);
            fadd(0, 1, 0);
        }
        fscale(0, ONE_OVER_2048);
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        cb_pop_front(CB_SUM, 8);
        cb_reserve_back(CB_R, 1);
        tile_regs_wait();
        pack_to(0, CB_R, 0);
        tile_regs_release();
        cb_push_back(CB_R, 1);
    }

    // 4. Owner: x_norm = x_res * r -> CB_XS (1 bf16 tile)
    if (is_main) {
        cb_wait_front(CB_R, 1);
        tile_regs_acquire();
        load(CB_XRES, 0, 0);
        load(CB_R, 0, 1);
        fmul(0, 1, 0);
        tile_regs_commit();
        cb_pop_front(CB_R, 1);
        cb_reserve_back(CB_XS, 1);
        tile_regs_wait();
        pack_to(0, CB_XS, 0);
        tile_regs_release();
        cb_push_back(CB_XS, 1);
    }
}

// ---------------------------------------------------------------- QKV + RoPE
NOINL void qkv_trisc(uint32_t x) {
    cb_wait_front(CB_IN0, D_T);
    tile_regs_acquire();
    mm_init_f<DEC_FID>(CB_IN0, CB_W16);
    for (uint32_t kb = 0; kb < 8; ++kb) {
        cb_wait_front(CB_W16, DPAGE_T);
        for (uint32_t k = 0; k < 8; ++k) {
            mm_f<DEC_FID>(CB_IN0, CB_W16, kb * 8 + k, 2 * k + 0, 0);
            mm_f<DEC_FID>(CB_IN0, CB_W16, kb * 8 + k, 2 * k + 1, 1);
        }
        cb_pop_front(CB_W16, DPAGE_T);
    }
    uint32_t o0 = 0, o1 = 1;
    if (x < 9) {
        // Local RoPE (resident CB_ROPE: [cos0, sin0, cos1, sin1])
        load(CB_ROPE, 0, 2);
        load(CB_ROPE, 1, 3);
        load(CB_ROPE, 2, 4);
        load(CB_ROPE, 3, 5);
        fmul(0, 2, 6);
        fmul(1, 3, 7);
        fadd(6, 7, 6);  // out0 = x0 cos0 + x1 sin0
        fmul(1, 4, 7);
        fmul(0, 5, 2);
        fadd(7, 2, 7);  // out1 = x1 cos1 + x0 sin1
        o0 = 6;
        o1 = 7;
    }
    tile_regs_commit();
    cb_pop_front(CB_IN0, D_T);
    cb_reserve_back(CB_QKVO, 2);
    tile_regs_wait();
    pack_to(o0, CB_QKVO, 0);
    pack_to(o1, CB_QKVO, 1);
    tile_regs_release();
    cb_push_back(CB_QKVO, 2);
}

// ---------------------------------------------------------------- Flash attention part (1..6 keys)
__attribute__((noinline, noclone, flatten)) void flash_part_dec(
    uint32_t kv_cb, uint32_t kv_v_off, uint32_t n, bool mask_all, bool mask_last) {
    cb_reset_n(CB_SS, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_Q, kv_cb, 1);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < DH_T; ++d) {
            mm_f<ATT_FID>(CB_Q, kv_cb, d, i * DH_T + d, i);
        }
    }
    if (mask_all) {
        for (uint32_t i = 0; i < n; ++i) {
            load(CB_MSK, i, 7);
            fadd(i, 7, i);
        }
    } else if (mask_last) {
        load(CB_MSK, 0, 7);
        fadd(n - 1, 7, n - 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_to(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

    // m = rowmax
    reconfig_data_format(CB_SS, CB_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, CB_M);
    cb_reserve_back(CB_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_SS, CB_CONST, i, CONST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_M, 0);
    tile_regs_release();
    reduce_uninit(CB_SS);
    cb_push_back(CB_M, 1);
    cb_wait_front(CB_M, 1);

    // m broadcast -> CB_MLOC
    reconfig_data_format(CB_CONST, CB_M);
    mul_bcast_cols_init(CB_CONST, CB_M);
    cb_reserve_back(CB_MLOC, 1);
    tile_regs_acquire();
    mul_tiles_bcast_cols(CB_CONST, CB_M, CONST_ONES, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_MLOC, 0);
    tile_regs_release();
    cb_push_back(CB_MLOC, 1);

    // P = exp(S - m)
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

    // l = sum P @ ONES -> CB_LLOC
    cb_reserve_back(CB_LLOC, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_SS, CB_CONST);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::HiFi4>(CB_SS, CB_CONST, i, CONST_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_LLOC, 0);
    tile_regs_release();
    cb_push_back(CB_LLOC, 1);

    // O = sum P @ V -> CB_OP
    cb_reserve_back(CB_OP, DH_T);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(CB_SS, kv_cb);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < DH_T; ++d) {
            mm_f<ATT_FID>(CB_SS, kv_cb, i, kv_v_off + i * DH_T + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < DH_T; ++d) {
        pack_to(d, CB_OP, d);
    }
    tile_regs_release();
    cb_push_back(CB_OP, DH_T);
    cb_pop_front(CB_SS, n);
}

// Local 2-pass unnormalized merge on decode chunk c = 6 when step >= 128 (outputs to CB_CTXO, CB_M2, CB_S_OUT)
NOINL void merge_2_unnorm() {
    cb_reset_n(CB_D, 2, T32);
    cb_wait_front(CB_OP, 2 * DH_T);
    cb_wait_front(CB_MLOC, 2);
    cb_wait_front(CB_LLOC, 2);
    tile_regs_acquire();
    load(CB_MLOC, 0, 0);
    load(CB_MLOC, 1, 1);
    fmax(0, 1, 2);       // m_tot
    fsub(0, 2, 0);
    fexp(0);             // w0
    fsub(1, 2, 1);
    fexp(1);             // w1
    load(CB_LLOC, 0, 3);
    fmul(3, 0, 3);
    load(CB_LLOC, 1, 4);
    fmul(4, 1, 4);
    fadd(3, 4, 3);       // l_tot
    load(CB_CONST, CONST_IDENT, 5);
    fmul(0, 5, 0);       // diag(w0)
    fmul(1, 5, 1);       // diag(w1)
    tile_regs_commit();
    cb_reserve_back(CB_D, 2);
    cb_reserve_back(CB_M2, 1);
    cb_reserve_back(CB_S_OUT, 1);
    tile_regs_wait();
    pack_to(0, CB_D, 0);
    pack_to(1, CB_D, 1);
    pack_to(2, CB_M2, 0);
    pack_to(3, CB_S_OUT, 0);
    tile_regs_release();
    cb_push_back(CB_D, 2);
    cb_push_back(CB_M2, 1);
    cb_push_back(CB_S_OUT, 1);

    cb_wait_front(CB_D, 2);
    cb_reserve_back(CB_CTXO, DH_T);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_D, CB_OP);
    for (uint32_t d = 0; d < DH_T; ++d) {
        mm_f<MathFidelity::HiFi4>(CB_D, CB_OP, 0, d, d);
        mm_f<MathFidelity::HiFi4>(CB_D, CB_OP, 1, DH_T + d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < DH_T; ++d) {
        pack_to(d, CB_CTXO, d);
    }
    tile_regs_release();
    cb_push_back(CB_CTXO, DH_T);
    cb_pop_front(CB_D, 2);
    cb_pop_front(CB_OP, 2 * DH_T);
    cb_pop_front(CB_MLOC, 2);
    cb_pop_front(CB_LLOC, 2);
}

// Merger (h, 0): merge 7 parts (CB_PART, CB_PM, CB_PL) -> CB_CTXO (8 bf16 tiles) using exact spill merge
__attribute__((noinline, noclone, flatten)) void merge_7_parts() {
    constexpr uint32_t NP = N_ATTN_CH;  // 7
    cb_wait_front(CB_PART, NP * DH_T);
    cb_wait_front(CB_PM, NP);
    cb_wait_front(CB_PL, NP);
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
    tile_regs_commit();
    cb_reserve_back(CB_SPILL, NP);
    tile_regs_wait();
    for (uint32_t i = 0; i < NP; ++i) {
        pack_to(1 + i, CB_SPILL, i);
    }
    tile_regs_release();
    cb_push_back(CB_SPILL, NP);
    cb_wait_front(CB_SPILL, NP);

    cb_reserve_back(CB_D, NP);
    tile_regs_acquire();
    load(CB_PL, 0, 0);
    load(CB_SPILL, 0, 1);
    fmul(0, 1, 0);
    for (uint32_t i = 1; i < NP; ++i) {
        load(CB_PL, i, 7);
        load(CB_SPILL, i, 1);
        fmul(7, 1, 7);
        fadd(0, 7, 0);
    }
    frecip(0);
    for (uint32_t i = 0; i < NP; ++i) {
        load(CB_SPILL, i, 1 + i);
    }
    for (uint32_t i = 0; i < NP; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    load(CB_CONST, CONST_IDENT, 0);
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
    cb_pop_front(CB_SPILL, NP);

    cb_wait_front(CB_D, NP);
    cb_reserve_back(CB_CTXO, DH_T);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(CB_D, CB_PART);
    for (uint32_t i = 0; i < NP; ++i) {
        for (uint32_t d = 0; d < DH_T; ++d) {
            mm_f<MathFidelity::HiFi4>(CB_D, CB_PART, i, i * DH_T + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < DH_T; ++d) {
        pack_to(d, CB_CTXO, d);
    }
    tile_regs_release();
    cb_push_back(CB_CTXO, DH_T);
    cb_pop_front(CB_D, NP);
    cb_pop_front(CB_PART, NP * DH_T);
    cb_pop_front(CB_PM, NP);
    cb_pop_front(CB_PL, NP);
}

// ---------------------------------------------------------------- O_proj + Residual 1
NOINL void o_proj_trisc() {
    cb_wait_front(CB_IN0, D_T);
    cb_wait_front(CB_XRES, 1);
    tile_regs_acquire();
    load(CB_XRES, 0, 0);
    mm_init_f<DEC_FID>(CB_IN0, CB_W8);
    for (uint32_t kb = 0; kb < 4; ++kb) {
        cb_wait_front(CB_W8, DPAGE_T);
        for (uint32_t k = 0; k < DPAGE_T; ++k) {
            mm_f<DEC_FID>(CB_IN0, CB_W8, kb * DPAGE_T + k, k, 0);
        }
        cb_pop_front(CB_W8, DPAGE_T);
    }
    tile_regs_commit();
    cb_pop_front(CB_IN0, D_T);
    cb_reserve_back(CB_XRES, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_pop_front(CB_XRES, 1);
}

// ---------------------------------------------------------------- Gate|Up + GeGLU (8 h tiles)
NOINL void ug_trisc() {
    cb_wait_front(CB_IN0, D_T);
    cb_reserve_back(CB_H, 8);
    for (uint32_t j = 0; j < 8; ++j) {
        tile_regs_acquire();
        mm_init_f<DEC_FID>(CB_IN0, CB_W8);
        for (uint32_t kb = 0; kb < 8; ++kb) {
            cb_wait_front(CB_W8, DPAGE_T);
            for (uint32_t k = 0; k < 8; ++k) {
                mm_f<DEC_FID>(CB_IN0, CB_W8, kb * 8 + k, 2 * k + 0, 0);
                mm_f<DEC_FID>(CB_IN0, CB_W8, kb * 8 + k, 2 * k + 1, 1);
            }
            cb_pop_front(CB_W8, DPAGE_T);
        }
        dec_gelu_init();
        dec_gelu(1);
        fmul(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_H, j);
        tile_regs_release();
    }
    cb_push_back(CB_H, 8);
    cb_pop_front(CB_IN0, D_T);
}

// ---------------------------------------------------------------- Down + Col Reduce + Residual 2
NOINL void down_reduce_trisc() {
    cb_wait_front(CB_HG, 64);
    for (uint32_t k_out = 0; k_out < 8; ++k_out) {
        tile_regs_acquire();
        mm_init_f<DEC_FID>(CB_HG, CB_W8);
        for (uint32_t kb = 0; kb < 4; ++kb) {
            cb_wait_front(CB_W8, DPAGE_T);
            for (uint32_t k = 0; k < DPAGE_T; ++k) {
                mm_f<DEC_FID>(CB_HG, CB_W8, kb * DPAGE_T + k, k, 0);
            }
            cb_pop_front(CB_W8, DPAGE_T);
        }
        tile_regs_commit();
        cb_reserve_back(CB_DP, 1);
        tile_regs_wait();
        pack_to(0, CB_DP, 0);
        tile_regs_release();
        cb_push_back(CB_DP, 1);
    }
    cb_pop_front(CB_HG, 64);

    // Column reduce + Residual 2
    cb_wait_front(CB_RED, 8);
    cb_wait_front(CB_XRES, 1);
    tile_regs_acquire();
    load(CB_XRES, 0, 0);
    for (uint32_t i = 0; i < 8; ++i) {
        load(CB_RED, i, 1);
        fadd(0, 1, 0);
    }
    tile_regs_commit();
    cb_pop_front(CB_RED, 8);
    cb_reserve_back(CB_XRES, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_pop_front(CB_XRES, 1);
}

}  // namespace

void kernel_main() {
    const uint32_t x = get_arg_val<uint32_t>(DA_X);
    const uint32_t y = get_arg_val<uint32_t>(DA_Y);
    const uint32_t role = get_arg_val<uint32_t>(DA_ROLE);
    const bool is_main = (role & DR_MAIN) != 0;
    const bool is_pair = (role & DR_PAIR) != 0;
    const bool is_unit = (role & DR_UNIT) != 0;
    const bool is_merger = (role & DR_MERGER) != 0;
    const bool is_hub = (role & DR_HUB) != 0;

    if (!is_main && !is_pair && !is_hub) {
        return;  // Idle cores do no TRISC work
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_XS);

    // Wait for constants (also ensures ctrl has been multicast by HUB into CB_SYNC!)
    cb_wait_front(CB_CONST, N_CONSTS);

    // Read (step, ptv) from CB_SYNC via read_tile_value (UNPACK reads L1 -> mailboxes to MATH/PACK!)
    // Word offset in CB_SYNC: DS_CTRL * (DSTRIDE / 4) + {1: step, 3: ptv}
    const uint32_t step = read_tile_value(CB_SYNC, 0, DS_CTRL * 4 + 1);
    const uint32_t ptv = read_tile_value(CB_SYNC, 0, DS_CTRL * 4 + 3);
    const uint32_t n_dec = (step >> 5) + 1;

    // Wait for resident RoPE tiles on Q/K pair cores
    if (is_pair && x < 9) {
        cb_wait_front(CB_ROPE, 4);
    }

    // Boot: owners scale embedded token slice by sqrt(2048) -> CB_XRES (1 fp32 tile)
    if (is_main) {
        cb_wait_front(CB_EMB, 1);
        tile_regs_acquire();
        load(CB_EMB, 0, 0);
        fscale(0, EMB_SCALE_BITS);
        tile_regs_commit();
        cb_pop_front(CB_EMB, 1);
        cb_reserve_back(CB_XRES, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
    }

    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        // Phase 1: RMSNorm 1
        rms_trisc(role);

        // Phase 2: QKV + RoPE
        if (is_pair) {
            qkv_trisc(x);
        }

        // Phase 3: Attention + Merge
        if (is_unit) {
            cb_wait_front(CB_Q, DH_T);
            if (y < N_PRE_CH) {
                uint32_t k0 = 0, nk = 0;
                prefix_chunk_range(ptv, y, k0, nk);
                cb_wait_front(CB_KV8, 2 * MAX_PRE_PER_CH * DH_T);
                cb_wait_front(CB_MSK, MAX_PRE_PER_CH);
                flash_part_dec(CB_KV8, MAX_PRE_PER_CH * DH_T, nk, true, false);
                cb_pop_front(CB_KV8, 2 * MAX_PRE_PER_CH * DH_T);
                cb_pop_front(CB_MSK, MAX_PRE_PER_CH);
            } else {
                if (n_dec <= MAX_DEC_PASS) {
                    cb_wait_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
                    cb_wait_front(CB_MSK, MAX_PRE_PER_CH);
                    flash_part_dec(CB_KV16, MAX_DEC_PASS * DH_T, n_dec, false, true);
                    cb_pop_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
                    cb_pop_front(CB_MSK, MAX_PRE_PER_CH);
                } else {
                    cb_wait_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
                    cb_wait_front(CB_MSK, MAX_PRE_PER_CH);
                    flash_part_dec(CB_KV16, MAX_DEC_PASS * DH_T, MAX_DEC_PASS, false, false);
                    cb_pop_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
                    cb_pop_front(CB_MSK, MAX_PRE_PER_CH);

                    cb_wait_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
                    cb_wait_front(CB_MSK, MAX_PRE_PER_CH);
                    flash_part_dec(CB_KV16, MAX_DEC_PASS * DH_T, n_dec - MAX_DEC_PASS, false, true);
                    cb_pop_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
                    cb_pop_front(CB_MSK, MAX_PRE_PER_CH);

                    merge_2_unnorm();
                }
            }
            cb_pop_front(CB_Q, DH_T);
        }
        if (is_merger) {
            merge_7_parts();
        }

        // Phase 4: O_proj + Res1 + RMSNorm 2
        if (is_main) {
            o_proj_trisc();
        }
        rms_trisc(role);

        // Phase 5: Gate|Up + GeGLU
        if (is_main) {
            ug_trisc();
        }

        // Phase 6: Down + Col Reduce + Res2
        if (is_main) {
            down_reduce_trisc();
        }
    }

    // Epilogue: Final RMSNorm -> out_hidden
    rms_trisc(role);

    if (is_main) {
        cb_pop_front(CB_XRES, 1);
    }
    if (is_pair && x < 9) {
        cb_pop_front(CB_ROPE, 4);
    }
    cb_pop_front(CB_CONST, N_CONSTS);
}
