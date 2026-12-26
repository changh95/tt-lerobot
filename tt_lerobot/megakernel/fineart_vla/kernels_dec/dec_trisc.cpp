// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// FineART-VLA Stage 3B (SUBTASK_DECODE), TRISC:
//   - 1-Column-Per-DRAM-Bank 64-core engine with ROW_MOP=true + k_steps on every matmul
//   - Overlapped RMSNorm (H0 mul_acc2 + fast_rsqrt), full fp32 Down partials + fp32 8-way reduce
//   - Full 257,152-vocab on-device ct=4 lm_head (bfp8 via DEC_LM_BFP8=1 OR exact bf16 HiFi4 via DEC_LM_BFP8=0)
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
using pe_llk::add_acc;
using pe_llk::add_acc_init;
using pe_llk::fadd;
using pe_llk::fast_recip;
using pe_llk::fast_recip_init;
using pe_llk::fast_rsqrt;
using pe_llk::fast_rsqrt_init;
using pe_llk::fmax;
using pe_llk::fmul;
using pe_llk::fscale;
using pe_llk::fsub;
using pe_llk::load;
using pe_llk::mm_f;
using pe_llk::mm_init_f;
using pe_llk::mul_acc2;
using pe_llk::mul_acc2_init;
using pe_llk::pack_to;

namespace {

constexpr uint32_t EPS_BITS = get_compile_time_arg_val(DT_EPS);
constexpr uint32_t EMB_SCALE_BITS = get_compile_time_arg_val(DT_EMB_SCALE);

#ifdef DEC_MM_FID
constexpr MathFidelity DEC_FID = static_cast<MathFidelity>(DEC_MM_FID);
#else
constexpr MathFidelity DEC_FID = MathFidelity::HiFi2;
#endif
#ifdef DEC_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(DEC_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif
#ifdef DEC_EXP_APPROX
constexpr bool DEC_EXP_FAST = true;
#else
constexpr bool DEC_EXP_FAST = false;
#endif
#ifdef DEC_LM_BFP8
constexpr bool LM_USE_BFP8 = (DEC_LM_BFP8 != 0);
#else
constexpr bool LM_USE_BFP8 = false;
#endif

ALWI void dec_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::dec_gelu_fast_init)); }
ALWI void dec_gelu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, dec_calculate_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::R));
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

// ---------------------------------------------------------------- H0: Fast RMS r computation (overlapped!)
NOINL void h0_rms_trisc() {
    cb_wait_front(CB_IN0, D_T);
    cb_reserve_back(CB_SCR, 1);
    tile_regs_acquire();
    mul_acc2_init(CB_IN0, CB_IN0);
    for (uint32_t k = 0; k < D_T; ++k) {
        mul_acc2(CB_IN0, CB_IN0, k, k, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_SCR, 0);
    tile_regs_release();
    cb_push_back(CB_SCR, 1);
    cb_pop_front(CB_IN0, D_T);

    cb_wait_front(CB_SCR, 1);
    cb_reserve_back(CB_ROUT, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SCR);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_SCR, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SCR, CB_CONST, 0, 1, 1, 1)));
    UNPACK((llk_unpack_AB_matmul(CB_SCR, CB_CONST, 0, CONST_MEAN, 1, 1, 1)));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, 1)));
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_BITS);
    fast_rsqrt_init();
    fast_rsqrt(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_ROUT, 0);
    tile_regs_release();
    cb_pop_front(CB_SCR, 1);
    cb_push_back(CB_ROUT, 1);
}

// ---------------------------------------------------------------- Full 257,152-vocab on-device ct=4 lm_head!
// Computes `lm_groups` groups of 4 output tiles (128 vocab tokens/group) -> double-buffered fp32 CB_S_OUT!
NOINL void lm_head_trisc(uint32_t lm_groups) {
    cb_wait_front(CB_IN0, D_T);
    for (uint32_t g = 0; g < lm_groups; ++g) {
        cb_reserve_back(CB_S_OUT, LM_CT);
        tile_regs_acquire();
        if constexpr (LM_USE_BFP8) {
            reconfig_data_format(CB_W8, CB_IN0);
            MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, LM_CT, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, LM_CT, 1, D_T)));
            for (uint32_t pg = 0; pg < 16; ++pg) {
                cb_wait_front(CB_W8, DPAGE_T);
                UNPACK(({
                    for (uint32_t k = 0; k < 4; ++k) {
                        llk_unpack_AB_matmul(CB_IN0, CB_W8, pg * 4 + k, 4 * k, LM_CT, 1, D_T);
                    }
                }));
                MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, LM_CT, 1, 4)));
                cb_pop_front(CB_W8, DPAGE_T);
            }
        } else {
            reconfig_data_format(CB_W16, CB_IN0);
            MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE, true>(CB_IN0, CB_W16, 0, LM_CT, 1)));
            UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W16, 0, LM_CT, 1, D_T)));
            for (uint32_t pg = 0; pg < 32; ++pg) {
                cb_wait_front(CB_W16, LM_PAGE_T);
                UNPACK(({
                    for (uint32_t k = 0; k < 2; ++k) {
                        llk_unpack_AB_matmul(CB_IN0, CB_W16, pg * 2 + k, 4 * k, LM_CT, 1, D_T);
                    }
                }));
                MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE, true>(0, LM_CT, 1, 2)));
                cb_pop_front(CB_W16, LM_PAGE_T);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_S_OUT);
        for (uint32_t j = 0; j < LM_CT; ++j) {
            pack_tile<true>(j, CB_S_OUT, j);
        }
        tile_regs_release();
        cb_push_back(CB_S_OUT, LM_CT);
    }
    cb_pop_front(CB_IN0, D_T);
}

// ---------------------------------------------------------------- QKV + overlapped r_1 + RoPE (bfp8, ROW_MOP ct=2, k_steps=8)
NOINL void qkv_trisc(uint32_t pkind) {
    cb_wait_front(CB_IN0, D_T);
    cb_reserve_back(CB_QKVO, 2);
    tile_regs_acquire();
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<DEC_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, 1, D_T)));
    for (uint32_t kb = 0; kb < 8; ++kb) {
        cb_wait_front(CB_W8, DPAGE_T);
        UNPACK(({
            for (uint32_t k = 0; k < 8; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, kb * 8 + k, 2 * k, 2, 1, D_T);
            }
        }));
        MATH((llk_math_matmul<DEC_FID, MM_THROTTLE, true>(0, 2, 1, 8)));
        cb_pop_front(CB_W8, DPAGE_T);
    }
    cb_wait_front(CB_ROUT, 1);
    load(CB_ROUT, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 2, 1);
    uint32_t o0 = 0, o1 = 1;
    if (pkind != PK_V) {
        reconfig_data_format_srca(CB_ROPE);
        copy_init(CB_ROPE);
        copy_tile(CB_ROPE, 0, 2);
        copy_tile(CB_ROPE, 1, 3);
        copy_tile(CB_ROPE, 2, 4);
        copy_tile(CB_ROPE, 3, 5);
        fmul(0, 2, 6);
        fmul(1, 3, 7);
        fadd(6, 7, 6);
        fmul(1, 4, 7);
        fmul(0, 5, 2);
        fadd(7, 2, 7);
        o0 = 6;
        o1 = 7;
    }
    tile_regs_commit();
    cb_pop_front(CB_IN0, D_T);
    cb_pop_front(CB_ROUT, 1);
    tile_regs_wait();
    pack_reconfig_data_format(CB_QKVO);
    pack_tile<true>(o0, CB_QKVO, 0);
    pack_tile<true>(o1, CB_QKVO, 1);
    tile_regs_release();
    cb_push_back(CB_QKVO, 2);
}

// ---------------------------------------------------------------- Flash attention part (1..6 keys, ROW_MOP + in1_column_stride!)
__attribute__((noinline, noclone, flatten)) void flash_part_dec(
    uint32_t kv_cb, uint32_t kv_v_off, uint32_t n, bool mask_all, bool mask_last) {
    cb_reset_n(CB_SS, n, T16);
    cb_reserve_back(CB_SS, n);
    tile_regs_acquire();
    reconfig_data_format(kv_cb, CB_Q);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_Q, kv_cb, 1, n, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_Q, kv_cb, 1, n, 1, DH_T)));
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(kv_cb, DH_T)));
    UNPACK(({
        for (uint32_t d = 0; d < DH_T; ++d) {
            llk_unpack_AB_matmul(CB_Q, kv_cb, d, d, n, 1, DH_T);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, n, 1, DH_T)));
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(kv_cb, 1)));
    if (mask_all) {
        mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_MSK);
        for (uint32_t i = 0; i < n; ++i) {
            mm_f<MathFidelity::LoFi>(CB_CONST, CB_MSK, CONST_IDENT, i, i);
        }
    } else if (mask_last) {
        mm_init_f<MathFidelity::LoFi>(CB_CONST, CB_MSK);
        mm_f<MathFidelity::LoFi>(CB_CONST, CB_MSK, CONST_IDENT, 0, n - 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);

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

    reconfig_data_format(CB_SS, CB_M);
    sub_bcast_cols_init(CB_SS, CB_M);
    exp_tile_init<DEC_EXP_FAST>();
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        sub_tiles_bcast_cols(CB_SS, CB_M, i, 0, i);
        exp_tile<DEC_EXP_FAST>(i);
    }
    tile_regs_commit();
    cb_pop_front(CB_SS, n);
    cb_reserve_back(CB_SS, n);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SS);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, CB_SS, i);
    }
    tile_regs_release();
    cb_push_back(CB_SS, n);
    cb_wait_front(CB_SS, n);
    cb_pop_front(CB_M, 1);

    cb_reserve_back(CB_LLOC, 1);
    tile_regs_acquire();
    reconfig_data_format(CB_CONST, CB_SS);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(CB_SS, CB_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, CB_CONST, 0, 1, 1, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, CB_CONST, i, CONST_ONES, 1, 1, n);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, n)));
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, CB_LLOC, 0);
    tile_regs_release();
    cb_push_back(CB_LLOC, 1);

    cb_reserve_back(CB_OP, DH_T);
    tile_regs_acquire();
    reconfig_data_format(kv_cb, CB_SS);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(CB_SS, kv_cb, 0, DH_T, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_SS, kv_cb, 0, DH_T, 1, n)));
    UNPACK(({
        for (uint32_t i = 0; i < n; ++i) {
            llk_unpack_AB_matmul(CB_SS, kv_cb, i, kv_v_off + i * DH_T, DH_T, 1, n);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, DH_T, 1, n)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_OP);
    for (uint32_t d = 0; d < DH_T; ++d) {
        pack_tile<true>(d, CB_OP, d);
    }
    tile_regs_release();
    cb_push_back(CB_OP, DH_T);
    cb_pop_front(CB_SS, n);
}

NOINL void merge_2_unnorm() {
    cb_reset_n(CB_D, 2, T32);
    cb_wait_front(CB_OP, 2 * DH_T);
    cb_wait_front(CB_MLOC, 2);
    cb_wait_front(CB_LLOC, 2);
    tile_regs_acquire();
    load(CB_MLOC, 0, 0);
    load(CB_MLOC, 1, 1);
    fmax(0, 1, 2);
    fsub(0, 2, 0);
    exp_tile_init<DEC_EXP_FAST>();
    exp_tile<DEC_EXP_FAST>(0);
    fsub(1, 2, 1);
    exp_tile<DEC_EXP_FAST>(1);
    load(CB_LLOC, 0, 3);
    fmul(3, 0, 3);
    load(CB_LLOC, 1, 4);
    fmul(4, 1, 4);
    fadd(3, 4, 3);
    tile_regs_commit();
    cb_reserve_back(CB_D, 2);
    cb_reserve_back(CB_M2, 1);
    cb_reserve_back(CB_S_OUT, LM_CT);
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    pack_tile<true>(0, CB_D, 0);
    pack_tile<true>(1, CB_D, 1);
    pack_to(2, CB_M2, 0);
    pack_to(3, CB_S_OUT, 0);
    tile_regs_release();
    cb_push_back(CB_D, 2);
    cb_push_back(CB_M2, 1);
    cb_push_back(CB_S_OUT, LM_CT);

    cb_wait_front(CB_D, 2);
    cb_reserve_back(CB_CTXO, DH_T);
    tile_regs_acquire();
    mul_acc2_init(CB_D, CB_OP);
    for (uint32_t d = 0; d < DH_T; ++d) {
        mul_acc2(CB_D, CB_OP, 0, d, d);
        mul_acc2(CB_D, CB_OP, 1, DH_T + d, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_CTXO);
    for (uint32_t d = 0; d < DH_T; ++d) {
        pack_tile<true>(d, CB_CTXO, d);
    }
    tile_regs_release();
    cb_push_back(CB_CTXO, DH_T);
    cb_pop_front(CB_D, 2);
    cb_pop_front(CB_OP, 2 * DH_T);
    cb_pop_front(CB_MLOC, 2);
    cb_pop_front(CB_LLOC, 2);
}

__attribute__((noinline, noclone, flatten)) void merge_7_parts() {
    constexpr uint32_t NP = N_ATTN_CH;
    cb_wait_front(CB_OP, DH_T);
    cb_wait_front(CB_MLOC, 1);
    cb_wait_front(CB_LLOC, 1);
    cb_wait_front(CB_PART, 6 * DH_T);
    cb_wait_front(CB_PM, 6);
    cb_wait_front(CB_PL, 6);

    tile_regs_acquire();
    load(CB_MLOC, 0, 0);
    reconfig_data_format_srca(CB_PM);
    copy_init(CB_PM);
    binary_max_tile_init();
    for (uint32_t i = 0; i < 6; ++i) {
        copy_tile(CB_PM, i, 1);
        binary_max_tile(0, 1, 0);
    }
    load(CB_MLOC, 0, 1);
    reconfig_data_format_srca(CB_PM);
    copy_init(CB_PM);
    for (uint32_t i = 0; i < 6; ++i) {
        copy_tile(CB_PM, i, 2 + i);
    }
    sub_binary_tile_init();
    for (uint32_t i = 0; i < NP; ++i) {
        sub_binary_tile(1 + i, 0, 1 + i);
    }
    exp_tile_init<DEC_EXP_FAST>();
    for (uint32_t i = 0; i < NP; ++i) {
        exp_tile<DEC_EXP_FAST>(1 + i);
    }
    tile_regs_commit();
    cb_reserve_back(CB_SPILL, NP);
    tile_regs_wait();
    pack_reconfig_data_format(CB_SPILL);
    for (uint32_t i = 0; i < NP; ++i) {
        pack_tile<true>(1 + i, CB_SPILL, i);
    }
    tile_regs_release();
    cb_push_back(CB_SPILL, NP);
    cb_wait_front(CB_SPILL, NP);

    cb_reserve_back(CB_D, NP);
    tile_regs_acquire();
    load(CB_LLOC, 0, 0);
    load(CB_SPILL, 0, 1);
    fmul(0, 1, 0);
    for (uint32_t i = 1; i < NP; ++i) {
        load(CB_PL, i - 1, 7);
        load(CB_SPILL, i, 1);
        fmul(7, 1, 7);
        fadd(0, 7, 0);
    }
    fast_recip_init();
    fast_recip(0);
    reconfig_data_format_srca(CB_SPILL);
    copy_init(CB_SPILL);
    for (uint32_t i = 0; i < NP; ++i) {
        copy_tile(CB_SPILL, i, 1 + i);
    }
    mul_binary_tile_init();
    for (uint32_t i = 0; i < NP; ++i) {
        mul_binary_tile(1 + i, 0, 1 + i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_D);
    for (uint32_t i = 0; i < NP; ++i) {
        pack_tile<true>(1 + i, CB_D, i);
    }
    tile_regs_release();
    cb_push_back(CB_D, NP);
    cb_pop_front(CB_SPILL, NP);

    cb_wait_front(CB_D, NP);
    cb_reserve_back(CB_CTXO, DH_T);
    tile_regs_acquire();
    mul_acc2_init(CB_D, CB_OP);
    for (uint32_t d = 0; d < DH_T; ++d) {
        mul_acc2(CB_D, CB_OP, 0, d, d);
    }
    mul_acc2_init(CB_D, CB_PART);
    for (uint32_t i = 1; i < NP; ++i) {
        for (uint32_t d = 0; d < DH_T; ++d) {
            mul_acc2(CB_D, CB_PART, i, (i - 1) * DH_T + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_CTXO);
    for (uint32_t d = 0; d < DH_T; ++d) {
        pack_tile<true>(d, CB_CTXO, d);
    }
    tile_regs_release();
    cb_push_back(CB_CTXO, DH_T);
    cb_pop_front(CB_D, NP);
    cb_pop_front(CB_PART, 6 * DH_T);
    cb_pop_front(CB_PM, 6);
    cb_pop_front(CB_PL, 6);
    cb_pop_front(CB_OP, DH_T);
    cb_pop_front(CB_MLOC, 1);
    cb_pop_front(CB_LLOC, 1);
}

// ---------------------------------------------------------------- O_proj + Residual 1 (ROW_MOP ct=1, k_steps=16!)
NOINL void o_proj_trisc() {
    cb_wait_front(CB_IN0, D_T);
    cb_wait_front(CB_XRES, 1);
    tile_regs_acquire();
    load(CB_XRES, 0, 0);
    reconfig_data_format(CB_W8, CB_IN0);
    MATH((llk_math_matmul_init<DEC_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 1, 1, D_T)));
    for (uint32_t kb = 0; kb < 4; ++kb) {
        cb_wait_front(CB_W8, DPAGE_T);
        UNPACK(({
            for (uint32_t k = 0; k < DPAGE_T; ++k) {
                llk_unpack_AB_matmul(CB_IN0, CB_W8, kb * DPAGE_T + k, k, 1, 1, D_T);
            }
        }));
        MATH((llk_math_matmul<DEC_FID, MM_THROTTLE, true>(0, 1, 1, DPAGE_T)));
        cb_pop_front(CB_W8, DPAGE_T);
    }
    tile_regs_commit();
    cb_pop_front(CB_IN0, D_T);
    cb_pop_front(CB_XRES, 1);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_XS, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(0, CB_XS, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_XS, 1);
}

// ---------------------------------------------------------------- Gate|Up + overlapped r_2 + fast VectorMode::R GeGLU (8 h tiles)
NOINL void ug_trisc() {
    cb_wait_front(CB_IN0, D_T);
    cb_reserve_back(CB_H, 8);
    for (uint32_t j = 0; j < 8; ++j) {
        tile_regs_acquire();
        reconfig_data_format(CB_W8, CB_IN0);
        MATH((llk_math_matmul_init<DEC_FID, MM_THROTTLE, true>(CB_IN0, CB_W8, 0, 2, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_IN0, CB_W8, 0, 2, 1, D_T)));
        for (uint32_t kb = 0; kb < 8; ++kb) {
            cb_wait_front(CB_W8, DPAGE_T);
            UNPACK(({
                for (uint32_t k = 0; k < 8; ++k) {
                    llk_unpack_AB_matmul(CB_IN0, CB_W8, kb * 8 + k, 2 * k, 2, 1, D_T);
                }
            }));
            MATH((llk_math_matmul<DEC_FID, MM_THROTTLE, true>(0, 2, 1, 8)));
            cb_pop_front(CB_W8, DPAGE_T);
        }
        if (j == 0) {
            cb_wait_front(CB_ROUT, 1);
        }
        load(CB_ROUT, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        dec_gelu_init();
        dec_gelu(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, CB_H, j);
        tile_regs_release();
    }
    cb_push_back(CB_H, 8);
    cb_pop_front(CB_IN0, D_T);
    cb_pop_front(CB_ROUT, 1);
}

// ---------------------------------------------------------------- Down (ROW_MOP ct=4, k_steps=4, 2 groups -> full fp32!) + fp32 8-way reduce
NOINL void down_reduce_trisc() {
    cb_wait_front(CB_HG, KG_H_TILES);
    for (uint32_t grp = 0; grp < 2; ++grp) {
        cb_reserve_back(CB_DP, 4);
        tile_regs_acquire();
        reconfig_data_format(CB_W8, CB_HG);
        MATH((llk_math_matmul_init<DEC_FID, MM_THROTTLE, true>(CB_HG, CB_W8, 0, 4, 1)));
        UNPACK((llk_unpack_AB_matmul_init(CB_HG, CB_W8, 0, 4, 1, KG_H_TILES)));
        for (uint32_t pg = 0; pg < 16; ++pg) {
            cb_wait_front(CB_W8, DPAGE_T);
            UNPACK(({
                for (uint32_t k = 0; k < 4; ++k) {
                    llk_unpack_AB_matmul(CB_HG, CB_W8, pg * 4 + k, 4 * k, 4, 1, KG_H_TILES);
                }
            }));
            MATH((llk_math_matmul<DEC_FID, MM_THROTTLE, true>(0, 4, 1, 4)));
            cb_pop_front(CB_W8, DPAGE_T);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_DP);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile<true>(j, CB_DP, j);
        }
        tile_regs_release();
        cb_push_back(CB_DP, 4);
    }
    cb_pop_front(CB_HG, KG_H_TILES);

    cb_wait_front(CB_RED, N_KGROUPS);
    cb_wait_front(CB_XRES, 1);
    tile_regs_acquire();
    load(CB_XRES, 0, 0);
    reconfig_data_format_srca(CB_RED);
    copy_init(CB_RED);
    add_binary_tile_init();
    for (uint32_t i = 0; i < N_KGROUPS; ++i) {
        copy_tile(CB_RED, i, 1);
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    cb_pop_front(CB_RED, N_KGROUPS);
    cb_pop_front(CB_XRES, 1);
    cb_reserve_back(CB_XRES, 1);
    cb_reserve_back(CB_XS, 1);
    tile_regs_wait();
    pack_to(0, CB_XRES, 0);
    pack_to(0, CB_XS, 0);
    tile_regs_release();
    cb_push_back(CB_XRES, 1);
    cb_push_back(CB_XS, 1);
}

FORCE_INLINE uint32_t wait_tok_done() {
    cb_wait_front(CB_SYNC, 1);
    const uint32_t done = read_tile_value(CB_SYNC, 0, DS_TOK_MSG * 4 + 1);
    cb_pop_front(CB_SYNC, 1);
    return done;
}

}  // namespace

void kernel_main() {
    const uint32_t y = get_arg_val<uint32_t>(DA_Y);
    const uint32_t role = get_arg_val<uint32_t>(DA_ROLE);
    const uint32_t pkind = get_arg_val<uint32_t>(DA_PKIND);
    const uint32_t lm_groups = get_arg_val<uint32_t>(DA_LM_GROUPS);

    const bool is_main = (role & DR_MAIN) != 0;
    const bool is_pair = (role & DR_PAIR) != 0;
    const bool is_unit = (role & DR_UNIT) != 0;
    const bool is_preunit = (role & DR_PREUNIT) != 0;
    const bool is_merger = (role & DR_MERGER) != 0;
    const bool is_h0 = (role & DR_H0) != 0;

    if (!is_main && !is_h0) {
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN0, CB_W8, CB_XS);

    cb_wait_front(CB_SYNC, 1);
    const uint32_t start_step = read_tile_value(CB_SYNC, 0, DS_CTRL * 4 + 1);
    const uint32_t ptv = read_tile_value(CB_SYNC, 0, DS_CTRL * 4 + 3);
    const uint32_t max_steps = read_tile_value(CB_SYNC, 0, DS_CTRL * 4 + 5);
    const uint32_t mode = read_tile_value(CB_SYNC, 0, DS_CTRL * 4 + 6);
    cb_pop_front(CB_SYNC, 1);

    const bool do_init_lm = (mode & MODE_INIT_LMHEAD) != 0u;
    const bool do_loop_lm = (mode & MODE_LOOP_LMHEAD) != 0u;
    const bool do_write_h = (mode & MODE_WRITE_HIDDEN) != 0u;
    const uint32_t n_decode_max = do_init_lm ? (max_steps > 0u ? max_steps - 1u : 0u) : max_steps;

    cb_wait_front(CB_CONST, N_CONSTS);

    if (is_h0) {
        if (do_init_lm && wait_tok_done() != 0u) {
            cb_pop_front(CB_CONST, N_CONSTS);
            return;
        }
        for (uint32_t s = 0u; s < n_decode_max; ++s) {
            for (uint32_t l = 0u; l < N_LAYERS; ++l) {
                h0_rms_trisc();  // r_1
                h0_rms_trisc();  // r_2
            }
            if (do_write_h) {
                h0_rms_trisc();  // r_final
            }
            if (do_loop_lm && wait_tok_done() != 0u) {
                break;
            }
        }
        cb_pop_front(CB_CONST, N_CONSTS);
        return;
    }

    uint32_t pre_k0 = 0, pre_nk = 0;
    if (is_preunit) {
        prefix_chunk_range(ptv, y, pre_k0, pre_nk);
        cb_wait_front(CB_MSK, MAX_PRE_PER_CH);
    }

    if (do_init_lm) {
        lm_head_trisc(lm_groups);
        if (wait_tok_done() != 0u) {
            if (is_preunit) {
                cb_pop_front(CB_MSK, MAX_PRE_PER_CH);
            }
            cb_pop_front(CB_CONST, N_CONSTS);
            return;
        }
    }

    for (uint32_t s = 0u; s < n_decode_max; ++s) {
        const uint32_t step = start_step + s;
        const uint32_t n_dec = (step >> 5) + 1u;

        if (is_pair && pkind != PK_V) {
            cb_wait_front(CB_ROPE, 4);
        }
        if (is_unit && !is_preunit) {
            cb_wait_front(CB_MSK, MAX_PRE_PER_CH);
        }

        cb_wait_front(CB_EMB, 1);
        tile_regs_acquire();
        load(CB_EMB, 0, 0);
        fscale(0, EMB_SCALE_BITS);
        tile_regs_commit();
        cb_pop_front(CB_EMB, 1);
        cb_reserve_back(CB_XRES, 1);
        cb_reserve_back(CB_XS, 1);
        tile_regs_wait();
        pack_to(0, CB_XRES, 0);
        pack_to(0, CB_XS, 0);
        tile_regs_release();
        cb_push_back(CB_XRES, 1);
        cb_push_back(CB_XS, 1);

        for (uint32_t l = 0u; l < N_LAYERS; ++l) {
            if (is_pair) {
                qkv_trisc(pkind);
            }
            if (is_unit) {
                cb_wait_front(CB_Q, DH_T);
                if (is_preunit) {
                    cb_wait_front(CB_KV8, 2 * MAX_PRE_PER_CH * DH_T);
                    flash_part_dec(CB_KV8, MAX_PRE_PER_CH * DH_T, pre_nk, true, false);
                    cb_pop_front(CB_KV8, 2 * MAX_PRE_PER_CH * DH_T);
                } else {
                    if (n_dec <= MAX_DEC_PASS) {
                        cb_wait_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
                        flash_part_dec(CB_KV16, MAX_DEC_PASS * DH_T, n_dec, false, true);
                        cb_pop_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
                    } else {
                        cb_wait_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
                        flash_part_dec(CB_KV16, MAX_DEC_PASS * DH_T, MAX_DEC_PASS, false, false);
                        cb_pop_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);

                        cb_wait_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
                        flash_part_dec(CB_KV16, MAX_DEC_PASS * DH_T, n_dec - MAX_DEC_PASS, false, true);
                        cb_pop_front(CB_KV16, 2 * MAX_DEC_PASS * DH_T);

                        merge_2_unnorm();
                    }
                }
                cb_pop_front(CB_Q, DH_T);
            }
            if (is_merger) {
                merge_7_parts();
            }
            o_proj_trisc();
            ug_trisc();
            down_reduce_trisc();
        }

        if (is_pair && pkind != PK_V) {
            cb_pop_front(CB_ROPE, 4);
        }
        if (is_unit && !is_preunit) {
            cb_pop_front(CB_MSK, MAX_PRE_PER_CH);
        }

        if (do_write_h) {
            cb_wait_front(CB_ROUT, 1);
            cb_wait_front(CB_XRES, 1);
            tile_regs_acquire();
            load(CB_XRES, 0, 0);
            load(CB_ROUT, 0, 1);
            fmul(0, 1, 0);
            tile_regs_commit();
            cb_pop_front(CB_ROUT, 1);
            cb_pop_front(CB_XRES, 1);
            cb_reserve_back(CB_XS, 1);
            tile_regs_wait();
            pack_to(0, CB_XS, 0);
            tile_regs_release();
            cb_push_back(CB_XS, 1);
        } else {
            cb_pop_front(CB_XRES, 1);
        }

        if (do_loop_lm) {
            lm_head_trisc(lm_groups);
            if (wait_tok_done() != 0u) {
                break;
            }
        }
    }

    if (is_preunit) {
        cb_pop_front(CB_MSK, MAX_PRE_PER_CH);
    }
    cb_pop_front(CB_CONST, N_CONSTS);
}
