// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prefix engine, TRISC: optimized 27L SigLIP + projector + embedding + 18L PaliGemma-2B prefill:
//   - Compile-time RP-specialized ROW_MOP=true + k_steps=pc matmuls + hoisted init in W_VGU
//   - Grouped B=4 K-block accumulation in W_VDOWN (96 -> 24 partial reloads!)
//   - bfp8 intermediate activations (XN_S, QKV_S, CTX_S, H_S, XN_V, CTX_V) for 2x faster UnpB & DRAM!
//   - 1-pass non-chunked W_VATTN + 2-row batched W_SATTN with ROW_MOP + k_steps + in1 column stride
//   - 7-tile batched norm_row apply + fast rsqrt + ROW_MOP stats
#pragma once

#include "pe_common.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void pe_calculate_gelu_fast() {
#ifdef PE_DBG_GELU_EMPTY
    return;
#endif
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
inline void pe_gelu_fast_init() {}

template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void pe_calculate_exp21() {
#pragma GCC unroll 1
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat xlog2 = sfpi::dst_reg[0] * 1.4426950216293334961f + 127.f;
        xlog2 = sfpi::clamp(xlog2, 0.0f, 255.0f);
        sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
        sfpi::vInt ep = sfpi::exexp(z, sfpi::ExponentMode::Biased);
        sfpi::vFloat f =
            sfpi::convert<sfpi::vFloat>(sfpi::exman(z), sfpi::RoundMode::Nearest) * 1.1920928955078125e-07f;
        sfpi::vFloat q = f * 1.353495196e-02f + 5.200919136e-02f;
        q = q * f + 2.414447218e-01f;
        q = q * f + 6.930032969e-01f;
        q = q * f + 1.000002623e+00f;
        sfpi::dst_reg[0] = sfpi::setexp(q, ep);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace pe {

#ifdef PE_EXP_APPROX
ALWI void pe_exp_init() { exp_tile_init<true>(); }
ALWI void pe_exp(uint32_t idst) { exp_tile<true>(idst); }
#elif defined(PE_EXP_FAST)
ALWI void pe_exp_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::pe_gelu_fast_init)); }
ALWI void pe_exp(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, pe_calculate_exp21, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
#else
ALWI void pe_exp_init() { exp_tile_init<false>(); }
ALWI void pe_exp(uint32_t idst) { exp_tile<false>(idst); }
#endif

#ifdef PE_GELU_SFPLUT
ALWI void pe_gelu_init() { gelu_tile_init<true>(); }
ALWI void pe_gelu(uint32_t idst) { gelu_tile<true>(idst); }
#elif defined(PE_GELU_STOCK)
ALWI void pe_gelu_init() { gelu_tanh_tile_init(); }
ALWI void pe_gelu(uint32_t idst) { gelu_tanh_tile(idst); }
#else
ALWI void pe_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::pe_gelu_fast_init)); }
ALWI void pe_gelu(uint32_t idst) {
    MATH(
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, pe_calculate_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}
#endif

#ifdef PE_MM_FID
constexpr MathFidelity MM_FID_HI = static_cast<MathFidelity>(PE_MM_FID);
#else
constexpr MathFidelity MM_FID_HI = MathFidelity::HiFi2;
#endif
#ifdef PE_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(PE_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi2;
#endif

#if PE_ATT_FLAT == 1
#define PE_HOT __attribute__((noinline, noclone, flatten, optimize("Os")))
#elif PE_ATT_FLAT == 2
#define PE_HOT __attribute__((noinline, noclone, flatten))
#else
#define PE_HOT PE_OS
#endif

// Compile-time specialized block-matmul K loops (ROW_MOP=true + k_steps=pc, zero runtime branches on RP/FID!)
constexpr uint32_t RP_S = S_M / S_R;
constexpr uint32_t RP_V = (MT / RV <= 4u) ? (MT / RV) : SUB_ROWS;

template <MathFidelity FID, uint32_t RP>
NOINL void mm_k_t(uint32_t in0, uint32_t w_cb, uint32_t kt, uint32_t pc, uint32_t nq, bool wait_in0, bool do_init) {
    if (do_init) {
        reconfig_data_format(w_cb, in0);
        MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(in0, w_cb, 0, 2, RP)));
        UNPACK((llk_unpack_AB_matmul_init(in0, w_cb, 0, 2, RP, kt)));
    }
    const uint32_t pt = 2 * pc;
    UNPACK(({
        using namespace ckernel;
        using namespace ckernel::unpacker;
        const uint32_t op_a_id = get_operand_id(in0);
        const uint32_t op_b_id = get_operand_id(w_cb);
        const uint32_t ts_a = get_local_cb_interface(op_a_id).fifo_page_size;
        const uint32_t ts_b = get_local_cb_interface(op_b_id).fifo_page_size;
        volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
        if constexpr (RP > 2u) {
            TTI_MULDMAREG(0, p_gpr_unpack::TMP_LO, p_gpr_unpack::TILE_SIZE_B, p_gpr_unpack::KT_DIM);
        }
        for (uint32_t q = 0; q < nq; ++q) {
            if (wait_in0) {
                cb_wait_front(in0, RP * pc * (q + 1));
            }
            cb_wait_front(w_cb, pt);
#ifndef PE_DBG_NO_MATH
            const uint32_t base_a = get_local_cb_interface(op_a_id).fifo_rd_ptr - 1;
            const uint32_t base_b = get_local_cb_interface(op_b_id).fifo_rd_ptr - 1;
            uint32_t addr_a = base_a + (q * pc) * ts_a;
            uint32_t addr_b = base_b;
            if constexpr (RP > 2u) {
                // !reuse_a (ct=2 < RP): stream SrcB (RP tiles via MOP), step SrcA (2 cols)
                for (uint32_t k = 0; k < pc; ++k, addr_a += ts_a) {
                    for (uint32_t t = 0; t < 2u; ++t, addr_b += ts_b) {
                        wait_for_next_context(2);
                        _llk_unpack_configure_addresses_(addr_b, addr_a, cfg);
                        semaphore_post(semaphore::UNPACK_SYNC);
                        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
                        TTI_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                        TT_MOP(0, RP - 1, unp_cfg_context == 0 ? 0 : 0xff);
                        t6_semaphore_get(semaphore::UNPACK_SYNC);
                        switch_config_context(unp_cfg_context);
                    }
                }
            } else {
                // reuse_a (ct=2 >= RP): stream SrcA (2 cols via MOP), step SrcB (RP rows by kt*ts_a)
                const uint32_t row_step_a = kt * ts_a;
                const uint32_t col_step_b = 2u * ts_b;
                for (uint32_t k = 0; k < pc; ++k, addr_a += ts_a, addr_b += col_step_b) {
                    uint32_t aa = addr_a;
                    for (uint32_t t = 0; t < RP; ++t, aa += row_step_a) {
                        wait_for_next_context(2);
                        _llk_unpack_configure_addresses_(addr_b, aa, cfg);
                        semaphore_post(semaphore::UNPACK_SYNC);
                        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
                        TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                        TT_MOP(0, 1, unp_cfg_context == 0 ? 0 : 0xff);
                        t6_semaphore_get(semaphore::UNPACK_SYNC);
                        switch_config_context(unp_cfg_context);
                    }
                }
            }
#endif
            cb_pop_front(w_cb, pt);
        }
    }));
    MATH(({
        for (uint32_t q = 0; q < nq; ++q) {
            if (wait_in0) {
                cb_wait_front(in0, RP * pc * (q + 1));
            }
            cb_wait_front(w_cb, pt);
#ifndef PE_DBG_NO_MATH
            llk_math_matmul<FID, MM_THROTTLE, true>(0, 2, RP, pc);
#endif
            cb_pop_front(w_cb, pt);
        }
    }));
    PACK(({
        for (uint32_t q = 0; q < nq; ++q) {
            if (wait_in0) {
                cb_wait_front(in0, RP * pc * (q + 1));
            }
            cb_wait_front(w_cb, pt);
            cb_pop_front(w_cb, pt);
        }
    }));
}

template <uint32_t RP>
FORCE_INLINE void mm_k_dispatch_fid(
    uint32_t in0, uint32_t w_cb, uint32_t kt, uint32_t pc, uint32_t nq, uint32_t fid_hi, bool wait_in0, bool do_init) {
    if constexpr (MM_FID_HI == MathFidelity::LoFi) {
        mm_k_t<MathFidelity::LoFi, RP>(in0, w_cb, kt, pc, nq, wait_in0, do_init);
    } else {
        if (fid_hi) {
            mm_k_t<MM_FID_HI, RP>(in0, w_cb, kt, pc, nq, wait_in0, do_init);
        } else {
            mm_k_t<MathFidelity::LoFi, RP>(in0, w_cb, kt, pc, nq, wait_in0, do_init);
        }
    }
}

FORCE_INLINE void mm_k(
    uint32_t in0,
    uint32_t w_cb,
    uint32_t rp,
    uint32_t kt,
    uint32_t pc,
    uint32_t nq,
    uint32_t fid_hi,
    bool wait_in0,
    bool do_init = true) {
    if constexpr (RP_S == RP_V) {
        mm_k_dispatch_fid<RP_S>(in0, w_cb, kt, pc, nq, fid_hi, wait_in0, do_init);
    } else {
        if (rp == RP_V) {
            mm_k_dispatch_fid<RP_V>(in0, w_cb, kt, pc, nq, fid_hi, wait_in0, do_init);
        } else {
            mm_k_dispatch_fid<RP_S>(in0, w_cb, kt, pc, nq, fid_hi, wait_in0, do_init);
        }
    }
}

// Grouped mode-S K loop: accumulates `grp` consecutive K-blocks (in0 slots 0..grp-1, each RP*pc tiles) in ONE init!
template <MathFidelity FID, uint32_t RP>
NOINL void mm_k_s_t(uint32_t pc, uint32_t grp) {
    reconfig_data_format(P_W8, P_IN08);
    MATH((llk_math_matmul_init<FID, MM_THROTTLE, true>(P_IN08, P_W8, 0, 2, RP)));
    UNPACK((llk_unpack_AB_matmul_init(P_IN08, P_W8, 0, 2, RP, pc)));
    const uint32_t pt = 2 * pc;
    const uint32_t slot_tiles = RP * pc;
    for (uint32_t dq = 0; dq < grp; ++dq) {
        cb_wait_front(P_W8, pt);
#ifndef PE_DBG_NO_MATH
        const uint32_t base = dq * slot_tiles;
        UNPACK(({
            for (uint32_t k = 0; k < pc; ++k) {
                llk_unpack_AB_matmul(P_IN08, P_W8, base + k, 2 * k, 2, RP, pc);
            }
        }));
        MATH((llk_math_matmul<FID, MM_THROTTLE, true>(0, 2, RP, pc)));
#endif
        cb_pop_front(P_W8, pt);
    }
}

struct TOp {
    uint32_t kind, what, mode, rpb, kt, piece, np, p0, epi, fid_hi, wbf16, nkind, nk, nitems, it0, w_slots;
    uint32_t a[OA_N];
};

PE_OS void read_opd(TOp& o) {
    cb_wait_front(P_OPD, 1);
    uint32_t* f = &o.kind;
    for (uint32_t i = 0; i < OD_A; ++i) {
        f[i] = read_tile_value(P_OPD, 0, i);
    }
    if (o.kind != K_NOP) {
        for (uint32_t i = 0; i < OA_N; ++i) {
            o.a[i] = read_tile_value(P_OPD, 0, OD_A + i);
        }
    }
    cb_pop_front(P_OPD, 1);
}

PE_OS void epilogue(const TOp& o, uint32_t p) {
    const uint32_t rp = o.rpb;
    if (o.epi == E_RES_BIAS) {
        reconfig_data_format_srca(P_S16);
        copy_init(P_S16);
        copy_tile(P_S16, 0, 6);
        copy_tile(P_S16, 1, 7);
        add_binary_tile_init();
        for (uint32_t r = 0; r < rp; ++r) {
            add_binary_tile(2 * r, 6, 2 * r);
            add_binary_tile(2 * r + 1, 7, 2 * r + 1);
        }
    } else if (o.epi == E_BIAS_GELU) {
#ifndef PE_DBG_NO_GELU
        pe_gelu_init();
        for (uint32_t i = 0; i < 2 * rp; ++i) {
            pe_gelu(i);
        }
#endif
    } else if (o.epi == E_ROPE && p < 36) {
        reconfig_data_format_srca(P_S16);
        copy_init(P_S16);
        for (uint32_t r = 0; r < rp; ++r) {
            const uint32_t a = 2 * r, b = 2 * r + 1;
            copy_tile(P_S16, 4 * r + 1, 6);
            fmul(b, 6, 6);
            copy_tile(P_S16, 4 * r + 2, 7);
            fmul(b, 7, b);
            copy_tile(P_S16, 4 * r + 3, 7);
            fmul(a, 7, 7);
            fadd(b, 7, b);
            copy_tile(P_S16, 4 * r + 0, 7);
            fmul(a, 7, a);
            fadd(a, 6, a);
        }
    } else if (o.epi == E_GEGLU) {
        pe_gelu_init();
        for (uint32_t r = 0; r < rp; ++r) {
            pe_gelu(2 * r + 1);
        }
        mul_binary_tile_init();
        for (uint32_t r = 0; r < rp; ++r) {
            mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
        }
    }
}

PE_OS void rope_rows(uint32_t r0, uint32_t nr) {
    reconfig_data_format_srca(P_S16);
    copy_init(P_S16);
    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t a = 2 * (r - r0), b = a + 1;
        copy_tile(P_S16, 4 * r + 1, 6);
        fmul(b, 6, 6);
        copy_tile(P_S16, 4 * r + 2, 7);
        fmul(b, 7, b);
        copy_tile(P_S16, 4 * r + 3, 7);
        fmul(a, 7, 7);
        fadd(b, 7, b);
        copy_tile(P_S16, 4 * r + 0, 7);
        fmul(a, 7, a);
        fadd(a, 6, a);
    }
}

PE_OS void mm_rope_sub(const TOp& o, uint32_t icb, uint32_t w_cb, uint32_t p, bool first, uint32_t n16) {
    const uint32_t rp = o.rpb, kt = o.kt, nt = 2 * rp, ocb = out_cb(o, p);
    tile_regs_acquire();
    mm_k(icb, w_cb, rp, kt, o.piece, kt / o.piece, o.fid_hi, first, true);
    tile_regs_commit();
    cb_reserve_back(P_PART, nt);
    tile_regs_wait();
    pack_reconfig_data_format(P_PART);
    for (uint32_t i = 0; i < nt; ++i) {
        pack_tile<true>(i, P_PART, i);
    }
    tile_regs_release();
    cb_push_back(P_PART, nt);
    cb_wait_front(P_PART, nt);
    cb_reserve_back(ocb, nt);
    for (uint32_t r0 = 0; r0 < rp; r0 += 3) {
        const uint32_t nr = rp - r0 < 3 ? rp - r0 : 3;
        tile_regs_acquire();
        reconfig_data_format_srca(P_PART);
        copy_init(P_PART);
        for (uint32_t i = 0; i < 2 * nr; ++i) {
            copy_tile(P_PART, 2 * r0 + i, i);
        }
        rope_rows(r0, nr);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(ocb);
        for (uint32_t i = 0; i < 2 * nr; ++i) {
            pack_tile<true>(i, ocb, 2 * r0 + i);
        }
        tile_regs_release();
    }
    cb_push_back(ocb, nt);
    cb_pop_front(P_PART, nt);
    cb_pop_front(P_S16, n16);
}

NOINL void mm_k_rows(
    uint32_t in0,
    uint32_t w_cb,
    uint32_t rp,
    uint32_t r0,
    uint32_t nr,
    uint32_t kt,
    uint32_t pc,
    uint32_t nq,
    uint32_t fid_hi,
    bool wait_in0) {
    reconfig_data_format(w_cb, in0);
    if (fid_hi) {
        MATH((llk_math_matmul_init<MM_FID_HI, MM_THROTTLE, true>(in0, w_cb, 0, 2, nr)));
    } else {
        MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(in0, w_cb, 0, 2, nr)));
    }
    UNPACK((llk_unpack_AB_matmul_init(in0, w_cb, 0, 2, nr, kt)));
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(in0, rp * pc * (q + 1));
        }
        UNPACK(({
            for (uint32_t k = 0; k < pc; ++k) {
                llk_unpack_AB_matmul(in0, w_cb, r0 * kt + q * pc + k, q * 2 * pc + 2 * k, 2, nr, kt);
            }
        }));
        if (fid_hi) {
            MATH((llk_math_matmul<MM_FID_HI, MM_THROTTLE, true>(0, 2, nr, pc)));
        } else {
            MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 2, nr, pc)));
        }
    }
}

PE_OS void mm_r_sub(const TOp& o, uint32_t icb, uint32_t w_cb, uint32_t p0, uint32_t npairs) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc, pt = 2 * pc;
    for (uint32_t s = 0; s < npairs; ++s) {
        const uint32_t p = p0 + s;
        const uint32_t n16 = side16(o, p), n32 = side32(o), ocb = out_cb(o, p), nout = out_tiles(o);
        if (n16) {
            cb_wait_front(P_S16, n16);
        }
        if (n32) {
            cb_wait_front(P_S32, n32);
        }
        cb_wait_front(w_cb, nq * pt);
        cb_reserve_back(ocb, nout);
        for (uint32_t r0 = 0; r0 < rp; r0 += SUB_ROWS) {
            const uint32_t nr = rp - r0 < SUB_ROWS ? rp - r0 : SUB_ROWS;
            tile_regs_acquire();
            if (n32) {
                reconfig_data_format_srca(P_S32);
                copy_init(P_S32);
                for (uint32_t i = 0; i < 2 * nr; ++i) {
                    copy_tile(P_S32, 2 * r0 + i, i);
                }
            }
            mm_k_rows(icb, w_cb, rp, r0, nr, kt, pc, nq, o.fid_hi, s == 0 && r0 == 0);
            if (o.epi == E_ROPE && n16) {
                rope_rows(r0, nr);
            } else if (o.epi == E_GEGLU) {
                pe_gelu_init();
                for (uint32_t r = 0; r < nr; ++r) {
                    pe_gelu(2 * r + 1);
                }
                mul_binary_tile_init();
                for (uint32_t r = 0; r < nr; ++r) {
                    mul_binary_tile(2 * r, 2 * r + 1, 2 * r);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(ocb);
            if (o.epi == E_GEGLU) {
                for (uint32_t r = 0; r < nr; ++r) {
                    pack_tile<true>(2 * r, ocb, r0 + r);
                }
            } else {
                for (uint32_t i = 0; i < 2 * nr; ++i) {
                    pack_tile<true>(i, ocb, 2 * r0 + i);
                }
            }
            tile_regs_release();
        }
        cb_push_back(ocb, nout);
        cb_pop_front(w_cb, nq * pt);
        if (n16) {
            cb_pop_front(P_S16, n16);
        }
        if (n32) {
            cb_pop_front(P_S32, n32);
        }
    }
    cb_pop_front(icb, rp * kt);
}

PE_OS void mm_s_sub(const TOp& o, uint32_t npairs) {
    const uint32_t rp = o.rpb, pc = o.piece, nq = o.kt / pc, pt = 2 * pc, nt = 2 * rp;
    const uint32_t grp = mm_s_grp(rp);
    for (uint32_t kb = 0; kb < nq; kb += grp) {
        cb_wait_front(P_IN08, grp * rp * pc);
        for (uint32_t s = 0; s < npairs; ++s) {
            const uint32_t src = kb == 0 ? P_S32 : P_PART, dst = kb + grp == nq ? P_O16 : P_PART;
            cb_wait_front(src, nt);
            cb_wait_front(P_W8, grp * pt);
            cb_reserve_back(dst, nt);
            for (uint32_t r0 = 0; r0 < rp; r0 += SUB_ROWS) {
                const uint32_t nr = rp - r0 < SUB_ROWS ? rp - r0 : SUB_ROWS;
                tile_regs_acquire();
                reconfig_data_format_srca(src);
                copy_init(src);
                for (uint32_t i = 0; i < 2 * nr; ++i) {
                    copy_tile(src, 2 * r0 + i, i);
                }
                reconfig_data_format(P_W8, P_IN08);
                if (o.fid_hi) {
                    MATH((llk_math_matmul_init<MM_FID_HI, MM_THROTTLE, true>(P_IN08, P_W8, 0, 2, nr)));
                } else {
                    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(P_IN08, P_W8, 0, 2, nr)));
                }
                UNPACK((llk_unpack_AB_matmul_init(P_IN08, P_W8, 0, 2, nr, pc)));
                for (uint32_t dq = 0; dq < grp; ++dq) {
                    UNPACK(({
                        for (uint32_t k = 0; k < pc; ++k) {
                            llk_unpack_AB_matmul(P_IN08, P_W8, dq * rp * pc + r0 * pc + k, dq * pt + 2 * k, 2, nr, pc);
                        }
                    }));
                    if (o.fid_hi) {
                        MATH((llk_math_matmul<MM_FID_HI, MM_THROTTLE, true>(0, 2, nr, pc)));
                    } else {
                        MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 2, nr, pc)));
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(dst);
                for (uint32_t i = 0; i < 2 * nr; ++i) {
                    pack_tile<true>(i, dst, 2 * r0 + i);
                }
                tile_regs_release();
            }
            cb_push_back(dst, nt);
            cb_pop_front(src, nt);
            cb_pop_front(P_W8, grp * pt);
        }
        cb_pop_front(P_IN08, grp * rp * pc);
    }
}

// ================================================================ matmul, mode R (resident in0 band, N-outer)
PE_OS void mm_r(const TOp& o, uint32_t icb, uint32_t w_cb, uint32_t p0, uint32_t npairs) {
    const uint32_t rp = o.rpb, kt = o.kt;
    const bool hoist_mm = (o.epi == E_GEGLU);
    if (hoist_mm) {
        pack_reconfig_data_format(P_O8);
    }
    for (uint32_t s = 0; s < npairs; ++s) {
        const uint32_t p = p0 + s;
        const uint32_t n16 = side16(o, p), n32 = side32(o);
        if (n16) {
            cb_wait_front(P_S16, n16);
        }
        if constexpr (ROW_SUB) {
            if (o.epi == E_ROPE && n16 && rp > 3) {
                mm_rope_sub(o, icb, w_cb, p, s == 0, n16);
                continue;
            }
        }
        if (n32) {
            cb_wait_front(P_S32, n32);
        }
        tile_regs_acquire();
        if (o.epi == E_POS) {
            reconfig_data_format_srca(P_S16);
            copy_init(P_S16);
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                copy_tile(P_S16, i, i);
            }
        } else if (o.epi == E_BIAS || o.epi == E_BIAS_GELU) {
            reconfig_data_format_srca(P_S16);
            copy_init(P_S16);
            for (uint32_t r = 0; r < rp; ++r) {
                copy_tile(P_S16, 0, 2 * r);
                copy_tile(P_S16, 1, 2 * r + 1);
            }
        } else if (n32) {
            reconfig_data_format_srca(P_S32);
            copy_init(P_S32);
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                copy_tile(P_S32, i, i);
            }
        }
        mm_k(icb, w_cb, rp, kt, o.piece, kt / o.piece, o.fid_hi, s == 0, !hoist_mm || (s == 0));
        epilogue(o, p);
        tile_regs_commit();
        if (n16) {
            cb_pop_front(P_S16, n16);
        }
        if (n32) {
            cb_pop_front(P_S32, n32);
        }
        const uint32_t ocb = out_cb(o, p), nout = out_tiles(o);
        cb_reserve_back(ocb, nout);
        tile_regs_wait();
        if (!hoist_mm) {
            pack_reconfig_data_format(ocb);
        }
        if (o.epi == E_GEGLU) {
            for (uint32_t r = 0; r < rp; ++r) {
                pack_tile<true>(2 * r, ocb, r);
            }
        } else {
            for (uint32_t i = 0; i < nout; ++i) {
                pack_tile<true>(i, ocb, i);
            }
        }
        tile_regs_release();
        cb_push_back(ocb, nout);
    }
    cb_pop_front(icb, rp * kt);
}

// ================================================================ matmul, mode S (grouped B=4 K-blocks!)
NOINL void mm_s(const TOp& o, uint32_t npairs) {
    const uint32_t rp = o.rpb, pc = o.piece, nq = o.kt / pc, nt = 2 * rp;
    const uint32_t grp = mm_s_grp(rp);
    for (uint32_t kb = 0; kb < nq; kb += grp) {
        cb_wait_front(P_IN08, grp * rp * pc);
        for (uint32_t s = 0; s < npairs; ++s) {
            const uint32_t src = kb == 0 ? P_S32 : P_PART;
            cb_wait_front(src, nt);
            tile_regs_acquire();
            reconfig_data_format_srca(src);
            copy_init(src);
            for (uint32_t i = 0; i < nt; ++i) {
                copy_tile(src, i, i);
            }
            if constexpr (MM_FID_HI == MathFidelity::LoFi) {
                mm_k_s_t<MathFidelity::LoFi, RP_V>(pc, grp);
            } else {
                if (o.fid_hi) {
                    mm_k_s_t<MM_FID_HI, RP_V>(pc, grp);
                } else {
                    mm_k_s_t<MathFidelity::LoFi, RP_V>(pc, grp);
                }
            }
            tile_regs_commit();
            cb_pop_front(src, nt);
            const uint32_t dst = kb + grp == nq ? P_O16 : P_PART;
            cb_reserve_back(dst, nt);
            tile_regs_wait();
            pack_reconfig_data_format(dst);
            for (uint32_t i = 0; i < nt; ++i) {
                pack_tile<true>(i, dst, i);
            }
            tile_regs_release();
            cb_push_back(dst, nt);
        }
        cb_pop_front(P_IN08, grp * rp * pc);
    }
}

PE_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb;
    const bool in8 = in0_is_bfp8(o.what);
    const uint32_t icb = in8 ? P_IN08 : P_IN0;
    if (o.mode == MM_S) {
        cb_point(P_IN08, o.a[OA_IN0], mm_in0_slots(rp) * rp * o.piece, T8);
    } else {
        cb_point(icb, o.a[OA_IN0], rp * o.kt, in8 ? T8 : T16);
    }
    const uint32_t wcb = o.wbf16 ? P_W16 : P_W8;
    cb_point(wcb, o.a[OA_W], o.w_slots * 2 * o.piece, o.wbf16 ? T16 : T8);
    cb_point(P_S16, o.a[OA_S16], S16_PAGES, T16);
    cb_point(P_S32, o.a[OA_S32], 4 * rp, T16);
    cb_point(P_O16, o.a[OA_O16], 4 * rp, T16);
    cb_point(P_O8, o.a[OA_O8], 4 * rp, T8);
    cb_point(P_O32, o.a[OA_O32], 4 * rp, T32);
    if constexpr (RPB5) {
        if (rp > 4) {
            if (o.mode == MM_S) {
                cb_point(P_PART, o.a[OA_PART], 4 * 2 * rp, T32);
                mm_s_sub(o, o.np);
            } else {
                mm_r_sub(o, icb, wcb, o.p0, o.np);
            }
            return;
        }
    }
    if (o.mode == MM_S) {
        cb_point(P_PART, o.a[OA_PART], 3 * 2 * rp, T32);
        mm_s(o, o.np);
    } else {
        if constexpr (ROW_SUB) {
            if (o.epi == E_ROPE) {
                cb_point(P_PART, o.a[OA_PART], 2 * rp, T32);
            }
        }
        mm_r(o, icb, wcb, o.p0, o.np);
    }
}

// ================================================================ norms (7-tile batched apply -> bfp8 P_O8!)
ALWI void fpu_mul_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_mul(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}
ALWI void fpu_sub_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWSUB, BroadcastType::NONE, MathFidelity::LoFi>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_sub(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWSUB,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}

PE_HOT void norm_row(const TOp& o) {
    const uint32_t nk = o.nk;
    const bool ln = o.nkind == N_LN;
    const uint32_t ncg = ln ? NCG_S : NCG_VLM, w = nk / ncg;
    constexpr uint32_t ONE_OVER_2048 = 0x3A000000u;
    constexpr uint32_t ONE_OVER_1152 = 0x3A638E39u;
    constexpr uint32_t ONE_OVER_1152_32 = 0x37E38E39u;
    const uint32_t inv_n = ln ? ONE_OVER_1152 : ONE_OVER_2048;
    const uint32_t eps = ln ? EPS_S : EPS_V;

    tile_regs_acquire();
    mul_acc2_init(P_X32, P_X32);
    for (uint32_t k = 0; k < w; ++k) {
        cb_wait_front(P_X32, k + 1);
        mul_acc2(P_X32, P_X32, k, k, 0);
    }
    if (ln) {
        reconfig_data_format(P_CONST, P_X32);
        MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(P_X32, P_CONST, 0, 1, 1)));
        UNPACK((llk_unpack_AB_matmul_init(P_X32, P_CONST, 0, 1, 1, w)));
        UNPACK(({
            for (uint32_t k = 0; k < w; ++k) {
                llk_unpack_AB_matmul(P_X32, P_CONST, k, PC_ONES, 1, 1, w);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(1, 1, 1, w)));
    }
    tile_regs_commit();
    cb_reserve_back(P_O32, 2);
    tile_regs_wait();
    pack_reconfig_data_format(P_O32);
    pack_tile<true>(0, P_O32, 0);
    pack_tile<true>(1, P_O32, 1);
    tile_regs_release();
    cb_push_back(P_O32, 2);

    cb_wait_front(P_R, 2 * ncg);
    tile_regs_acquire();
    reconfig_data_format(P_CONST, P_R);
    MATH((llk_math_matmul_init<MathFidelity::HiFi3, MM_THROTTLE, true>(P_R, P_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(P_R, P_CONST, 0, 1, 1, 2 * ncg)));
    UNPACK(({
        for (uint32_t g = 0; g < ncg; ++g) {
            llk_unpack_AB_matmul(P_R, P_CONST, 2 * g, PC_ONES, 1, 1, 2 * ncg);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(0, 1, 1, ncg)));
    if (ln) {
        UNPACK(({
            for (uint32_t g = 0; g < ncg; ++g) {
                llk_unpack_AB_matmul(P_R, P_CONST, 2 * g + 1, PC_ONES, 1, 1, 2 * ncg);
            }
        }));
        MATH((llk_math_matmul<MathFidelity::HiFi3, MM_THROTTLE, true>(1, 1, 1, ncg)));
    }
    fscale(0, inv_n);
    if (ln) {
        fscale(1, ONE_OVER_1152_32);
        fmul(1, 1, 2);
        fsub(0, 2, 0);
    }
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps);
    fast_rsqrt_init();
    fast_rsqrt(0);
    tile_regs_commit();
    cb_pop_front(P_R, 2 * ncg);
    cb_reserve_back(P_SCR, 2);
    tile_regs_wait();
    pack_reconfig_data_format(P_SCR);
    pack_tile<true>(0, P_SCR, 0);
    pack_tile<true>(1, P_SCR, 1);
    tile_regs_release();
    cb_push_back(P_SCR, 2);
    cb_wait_front(P_SCR, 2);

    for (uint32_t k0 = 0; k0 < w; k0 += 7) {
        const uint32_t n = w - k0 < 7 ? w - k0 : 7;
        tile_regs_acquire();
        if (ln) {
            fpu_sub_init(P_X32, P_SCR);
            for (uint32_t j = 0; j < n; ++j) {
                fpu_sub(P_X32, P_SCR, k0 + j, 1, j);
            }
            reconfig_data_format_srca(P_SCR);
            copy_init(P_SCR);
            copy_tile(P_SCR, 0, 7);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < n; ++j) {
                mul_binary_tile(j, 7, j);
            }
        } else {
            fpu_mul_init(P_X32, P_SCR);
            for (uint32_t j = 0; j < n; ++j) {
                fpu_mul(P_X32, P_SCR, k0 + j, 0, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(P_O8);
        for (uint32_t j = 0; j < n; ++j) {
            cb_reserve_back(P_O8, 1);
            pack_tile<true>(j, P_O8, 0);
            cb_push_back(P_O8, 1);
        }
        tile_regs_release();
    }
    cb_pop_front(P_SCR, 2);
    cb_pop_front(P_X32, w);
}

PE_OS void run_norm(const TOp& o) {
    cb_point(P_X32, o.a[OA_X32], o.nk, T16);
    cb_point(P_O8, o.a[OA_O16], NORM_O16_PAGES, T8);
    cb_point(P_SCR, o.a[OA_SCR], 2, T32);
    cb_point(P_R, o.a[OA_R], 2 * (o.nkind == N_LN ? NCG_S : NCG_VLM) * P_R_ROUNDS, T32);
    cb_point(P_O32, o.a[OA_O32], 2, T32);
    cb_point(P_CONST, o.a[OA_CST], PC_N, T16);
    cb_wait_front(P_CONST, PC_N);
    for (uint32_t i = 0; i < o.nitems; ++i) {
        norm_row(o);
    }
    cb_pop_front(P_CONST, PC_N);
}

// ================================================================ attention (bfp8 CTX out!)
PE_HOT void v_attn_head(uint32_t q_off, uint32_t kv_v) {
    cb_reserve_back(P_SS, PTV);
    for (uint32_t t0 = 0; t0 < PTV; t0 += 8u) {
        const uint32_t n = (PTV - t0 < 8u) ? (PTV - t0) : 8u;
        tile_regs_acquire();
        reconfig_data_format(P_KV8, P_IN08);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(P_IN08, P_KV8, 1, n, 1)));
        UNPACK((llk_unpack_AB_matmul_init(P_IN08, P_KV8, 1, n, 1, V_DH)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(P_KV8, V_DH)));
        UNPACK(({
            for (uint32_t d = 0; d < V_DH; ++d) {
                llk_unpack_AB_matmul(P_IN08, P_KV8, q_off + d, t0 * V_DH + d, n, 1, V_DH);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, n, 1, V_DH)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(P_KV8, 1)));
        mm_init_f<MathFidelity::LoFi>(P_CONST, P_MSK);
        for (uint32_t i = 0; i < n; ++i) {
            mm_f<MathFidelity::LoFi>(P_CONST, P_MSK, PC_IDENT, t0 + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(P_SS);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, P_SS, t0 + i);
        }
        tile_regs_release();
    }
    cb_push_back(P_SS, PTV);
    cb_wait_front(P_SS, PTV);

    reconfig_data_format(P_SS, P_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(P_SS, P_CONST, P_M);
    cb_reserve_back(P_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < PTV; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(P_SS, P_CONST, i, PC_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, P_M, 0);
    tile_regs_release();
    reduce_uninit(P_SS);
    cb_push_back(P_M, 1);
    cb_wait_front(P_M, 1);

    cb_reserve_back(P_OP, PTV);
    reconfig_data_format(P_SS, P_M);
    sub_bcast_cols_init(P_SS, P_M);
    pe_exp_init();
    for (uint32_t t0 = 0; t0 < PTV; t0 += 8u) {
        const uint32_t n = (PTV - t0 < 8u) ? (PTV - t0) : 8u;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            sub_tiles_bcast_cols(P_SS, P_M, t0 + i, 0, i);
            pe_exp(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(P_OP);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, P_OP, t0 + i);
        }
        tile_regs_release();
    }
    cb_pop_front(P_SS, PTV);
    cb_pop_front(P_M, 1);
    cb_push_back(P_OP, PTV);
    cb_wait_front(P_OP, PTV);

    cb_reserve_back(P_PL, 1);
    tile_regs_acquire();
    reconfig_data_format(P_CONST, P_OP);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(P_OP, P_CONST, 0, 1, 1)));
    UNPACK((llk_unpack_AB_matmul_init(P_OP, P_CONST, 0, 1, 1, PTV)));
    UNPACK(({
        for (uint32_t i = 0; i < PTV; ++i) {
            llk_unpack_AB_matmul(P_OP, P_CONST, i, PC_ONES, 1, 1, PTV);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, 1, PTV)));
    fast_recip_init();
    fast_recip(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, P_PL, 0);
    tile_regs_release();
    cb_push_back(P_PL, 1);
    cb_wait_front(P_PL, 1);

    cb_reserve_back(P_O8, V_DH);
    for (uint32_t d0 = 0; d0 < V_DH; d0 += 4u) {
        tile_regs_acquire();
        reconfig_data_format(P_KV8, P_OP);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(P_OP, P_KV8, 0, 4, 1)));
        UNPACK((llk_unpack_AB_matmul_init(P_OP, P_KV8, 0, 4, 1, PTV)));
        UNPACK(({
            for (uint32_t i = 0; i < PTV; ++i) {
                llk_unpack_AB_matmul(P_OP, P_KV8, i, kv_v + i * V_DH + d0, 4, 1, PTV);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 4, 1, PTV)));
        load(P_PL, 0, 4);
        mul_binary_tile_init();
        for (uint32_t d = 0; d < 4u; ++d) {
            mul_binary_tile(d, 4, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(P_O8);
        for (uint32_t d = 0; d < 4u; ++d) {
            pack_tile<true>(d, P_O8, d0 + d);
        }
        tile_regs_release();
    }
    cb_push_back(P_O8, V_DH);
    cb_pop_front(P_OP, PTV);
    cb_pop_front(P_PL, 1);
}

// 2-row batched SigLIP attention on bfp8 Q (P_IN08), bfp8 K/V (P_KV8), bfp8 CTX out (P_O8)!
PE_HOT void s_attn_batch(uint32_t r0, uint32_t br, uint32_t kv_v) {
    const uint32_t q_off = r0 * S_DH;
    const uint32_t nt_ss = br * S_NK;

    cb_reserve_back(P_SS, nt_ss);
    if (br == 2u) {
        reconfig_data_format(P_KV8, P_IN08);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(P_IN08, P_KV8, 1, 4, 2)));
        UNPACK((llk_unpack_AB_matmul_init(P_IN08, P_KV8, 1, 4, 2, S_DH)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(P_KV8, S_DH)));
        for (uint32_t b = 0; b < 2u; ++b) {
            const uint32_t t0 = b * 4u;
            tile_regs_acquire();
            UNPACK(({
                for (uint32_t d = 0; d < S_DH; ++d) {
                    llk_unpack_AB_matmul(P_IN08, P_KV8, q_off + d, t0 * S_DH + d, 4, 2, S_DH);
                }
            }));
            MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, 4, 2, S_DH)));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(P_SS);
            for (uint32_t i = 0; i < 4u; ++i) {
                pack_tile<true>(i, P_SS, t0 + i);
                pack_tile<true>(4u + i, P_SS, S_NK + t0 + i);
            }
            tile_regs_release();
        }
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(P_KV8, 1)));
    } else {
        tile_regs_acquire();
        reconfig_data_format(P_KV8, P_IN08);
        MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(P_IN08, P_KV8, 1, S_NK, 1)));
        UNPACK((llk_unpack_AB_matmul_init(P_IN08, P_KV8, 1, S_NK, 1, S_DH)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(P_KV8, S_DH)));
        UNPACK(({
            for (uint32_t d = 0; d < S_DH; ++d) {
                llk_unpack_AB_matmul(P_IN08, P_KV8, q_off + d, d, S_NK, 1, S_DH);
            }
        }));
        MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, S_NK, 1, S_DH)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(P_KV8, 1)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(P_SS);
        for (uint32_t i = 0; i < S_NK; ++i) {
            pack_tile<true>(i, P_SS, i);
        }
        tile_regs_release();
    }
    cb_push_back(P_SS, nt_ss);
    cb_wait_front(P_SS, nt_ss);

    reconfig_data_format(P_SS, P_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(P_SS, P_CONST, P_M);
    cb_reserve_back(P_M, br);
    tile_regs_acquire();
    for (uint32_t r = 0; r < br; ++r) {
        const uint32_t sb = r * S_NK;
        for (uint32_t i = 0; i < S_NK; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(P_SS, P_CONST, sb + i, PC_ONES, r);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(P_M);
    for (uint32_t r = 0; r < br; ++r) {
        pack_tile<true>(r, P_M, r);
    }
    tile_regs_release();
    reduce_uninit(P_SS);
    cb_push_back(P_M, br);
    cb_wait_front(P_M, br);

    cb_reserve_back(P_OP, nt_ss);
    reconfig_data_format(P_SS, P_M);
    sub_bcast_cols_init(P_SS, P_M);
    pe_exp_init();
    for (uint32_t r = 0; r < br; ++r) {
        const uint32_t sb = r * S_NK;
        tile_regs_acquire();
        for (uint32_t i = 0; i < S_NK; ++i) {
            sub_tiles_bcast_cols(P_SS, P_M, sb + i, r, i);
            pe_exp(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(P_OP);
        for (uint32_t i = 0; i < S_NK; ++i) {
            pack_tile<true>(i, P_OP, sb + i);
        }
        tile_regs_release();
    }
    cb_pop_front(P_SS, nt_ss);
    cb_pop_front(P_M, br);
    cb_push_back(P_OP, nt_ss);
    cb_wait_front(P_OP, nt_ss);

    cb_reserve_back(P_PL, br);
    tile_regs_acquire();
    reconfig_data_format(P_CONST, P_OP);
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, true>(P_OP, P_CONST, 0, 1, br)));
    UNPACK((llk_unpack_AB_matmul_init(P_OP, P_CONST, 0, 1, br, S_NK)));
    UNPACK(({
        for (uint32_t i = 0; i < S_NK; ++i) {
            llk_unpack_AB_matmul(P_OP, P_CONST, i, PC_ONES, 1, br, S_NK);
        }
    }));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, true>(0, 1, br, S_NK)));
    fast_recip_init();
    for (uint32_t r = 0; r < br; ++r) {
        fast_recip(r);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(P_PL);
    for (uint32_t r = 0; r < br; ++r) {
        pack_tile<true>(r, P_PL, r);
    }
    tile_regs_release();
    cb_push_back(P_PL, br);
    cb_wait_front(P_PL, br);

    cb_reserve_back(P_O8, br * S_DH);
    tile_regs_acquire();
    reconfig_data_format(P_KV8, P_OP);
    MATH((llk_math_matmul_init<ATT_FID, MM_THROTTLE, true>(P_OP, P_KV8, 0, S_DH, br)));
    UNPACK((llk_unpack_AB_matmul_init(P_OP, P_KV8, 0, S_DH, br, S_NK)));
    UNPACK(({
        for (uint32_t i = 0; i < S_NK; ++i) {
            llk_unpack_AB_matmul(P_OP, P_KV8, i, kv_v + i * S_DH, S_DH, br, S_NK);
        }
    }));
    MATH((llk_math_matmul<ATT_FID, MM_THROTTLE, true>(0, S_DH, br, S_NK)));
    reconfig_data_format_srca(P_PL);
    copy_init(P_PL);
    for (uint32_t r = 0; r < br; ++r) {
        copy_tile(P_PL, r, 6u + r);
    }
    mul_binary_tile_init();
    for (uint32_t r = 0; r < br; ++r) {
        for (uint32_t d = 0; d < S_DH; ++d) {
            mul_binary_tile(r * S_DH + d, 6u + r, r * S_DH + d);
        }
    }
    tile_regs_commit();
    cb_pop_front(P_OP, nt_ss);
    cb_pop_front(P_PL, br);
    tile_regs_wait();
    pack_reconfig_data_format(P_O8);
    for (uint32_t i = 0; i < br * S_DH; ++i) {
        pack_tile<true>(i, P_O8, i);
    }
    tile_regs_release();
    cb_push_back(P_O8, br * S_DH);
}

PE_OS void run_attn(const TOp& o) {
    const bool v = o.what == W_VATTN;
    const uint32_t dh = v ? V_DH : S_DH, nk = v ? PTV : S_NK;
    const uint32_t qn = v ? 2 * V_DH : 3 * S_DH;
    const uint32_t ss_n = v ? PTV : 16u;
    cb_point(P_IN08, o.a[OA_Q], qn, T8);
    cb_point(P_KV8, o.a[OA_KV], 2 * nk * dh, T8);
    if (v) {
        cb_point(P_MSK, o.a[OA_MSK], PTV, T16);
    }
    cb_point(P_SS, o.a[OA_SS], ss_n, T16);
    cb_point(P_M, o.a[OA_M], v ? 1u : 2u, T16);
    cb_point(P_OP, o.a[OA_OP], ss_n, T16);
    cb_point(P_PL, o.a[OA_PL], v ? 1u : 2u, T32);
    cb_point(P_O8, o.a[OA_O16], 2 * dh, T8);
    cb_point(P_CONST, o.a[OA_CST], PC_N, T16);
    cb_wait_front(P_CONST, PC_N);
    if (v) {
        cb_wait_front(P_MSK, PTV);
    }
    const uint32_t kv_v = nk * dh;
    if (v) {
        cb_wait_front(P_KV8, 2 * nk * dh);
    }
    for (uint32_t it = 0; it < o.nitems; ++it) {
        uint32_t nr = 2;
        if (!v) {
            nr = ((o.it0 + it * NCORES) % (S_HEADS * 3)) % 3 < 2 ? 3 : 2;
        }
        cb_wait_front(P_IN08, qn);
        if (!v) {
            cb_wait_front(P_KV8, 2 * nk * dh);
            for (uint32_t r0 = 0; r0 < nr; r0 += 2u) {
                const uint32_t br = (nr - r0 < 2u) ? (nr - r0) : 2u;
                s_attn_batch(r0, br, kv_v);
            }
            cb_pop_front(P_KV8, 2 * nk * dh);
        } else {
            for (uint32_t h = 0; h < 2u; ++h) {
                v_attn_head(h * V_DH, kv_v);
            }
        }
        cb_pop_front(P_IN08, qn);
    }
    if (v) {
        cb_pop_front(P_KV8, 2 * nk * dh);
        cb_pop_front(P_MSK, PTV);
    }
    cb_pop_front(P_CONST, PC_N);
}

// ================================================================ embedding (tilize + scale) / pad rows (zeros)
PE_OS void run_embed(const TOp& o) {
    cb_point(P_S16, o.a[OA_S16], 16, T16);
    cb_point(P_O16, o.a[OA_O32], 16, T16);
    cb_point(P_CONST, o.a[OA_CST], PC_N, T16);
    cb_wait_front(P_CONST, PC_N);
    for (uint32_t i = 0; i < o.nitems; ++i) {
        const uint32_t it = o.it0 + i * NCORES;
        const bool pad = it / 4 >= LT;
        if (!pad) {
            cb_wait_front(P_S16, 16);
        }
        for (uint32_t t0 = 0; t0 < 16; t0 += 8) {
            tile_regs_acquire();
            if (!pad) {
                reconfig_data_format_srca(P_S16);
                copy_init(P_S16);
                for (uint32_t j = 0; j < 8; ++j) {
                    copy_tile(P_S16, t0 + j, j);
                }
                binop_with_scalar_tile_init();
                for (uint32_t j = 0; j < 8; ++j) {
                    mul_unary_tile(j, EMB_SCALE);
                }
            } else {
                reconfig_data_format_srca(P_CONST);
                copy_init(P_CONST);
                for (uint32_t j = 0; j < 8; ++j) {
                    copy_tile(P_CONST, PC_ZERO, j);
                }
            }
            tile_regs_commit();
            cb_reserve_back(P_O16, 8);
            tile_regs_wait();
            pack_reconfig_data_format(P_O16);
            for (uint32_t j = 0; j < 8; ++j) {
                pack_tile<true>(j, P_O16, j);
            }
            tile_regs_release();
            cb_push_back(P_O16, 8);
        }
        if (!pad) {
            cb_pop_front(P_S16, 16);
        }
    }
    cb_pop_front(P_CONST, PC_N);
}

// ================================================================ the op loop
PE_OS void run_trisc() {
    const uint32_t first = get_common_arg_val<uint32_t>(PA_OPFIRST);
    const uint32_t stop = get_common_arg_val<uint32_t>(PA_DBGSTOP);
    compute_kernel_hw_startup<SrcOrder::Reverse>(P_IN0, P_W8, P_O16);
    TOp o;
    const uint32_t reps = get_common_arg_val<uint32_t>(PA_REPS);
    for (uint32_t rep = 0; rep < reps; ++rep) {
        for (uint32_t op = first; op < stop; ++op) {
            read_opd(o);
            switch (o.kind) {
                case K_MM: run_mm(o); break;
                case K_NORM: run_norm(o); break;
                case K_ATTN: run_attn(o); break;
                case K_EMBED: run_embed(o); break;
                default: break;
            }
        }
    }
}

}  // namespace pe
