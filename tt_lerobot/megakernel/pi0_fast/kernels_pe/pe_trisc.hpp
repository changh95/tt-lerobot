// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0_fast standalone prefix engine, TRISC: SigLIP x 27, projector, embedding, full 18L VLM prefill + final RMSNorm.
#pragma once

#include "pe_llk.hpp"
#include "pe_common.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void pe_calculate_gelu_fast() {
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
}  // namespace ckernel::sfpu
#endif

namespace pe {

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
using pe_llk::mul_acc;
using pe_llk::mul_acc_init;
using pe_llk::pack_to;

ALWI void pe_exp_init() { exp_tile_init<false>(); }
ALWI void pe_exp(uint32_t idst) { exp_tile<false>(idst); }
ALWI void pe_gelu_init() { MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(sfpu::pe_gelu_fast_init)); }
ALWI void pe_gelu(uint32_t idst) {
    MATH(
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, pe_calculate_gelu_fast, (DST_ACCUM_MODE), idst, VectorMode::RC));
}

#ifdef PE_MM_FID
constexpr MathFidelity MM_FID_HI = static_cast<MathFidelity>(PE_MM_FID);
#else
constexpr MathFidelity MM_FID_HI = MathFidelity::HiFi2;
#endif
#ifdef PE_ATT_FID
constexpr MathFidelity ATT_FID = static_cast<MathFidelity>(PE_ATT_FID);
#else
constexpr MathFidelity ATT_FID = MathFidelity::HiFi3;
#endif

#if PE_ATT_FLAT == 1
#define PE_HOT __attribute__((noinline, noclone, flatten, optimize("Os")))
#elif PE_ATT_FLAT == 2
#define PE_HOT __attribute__((noinline, noclone, flatten))
#else
#define PE_HOT PE_OS
#endif

NOINL void mm_k(
    uint32_t in0, uint32_t w_cb, uint32_t rp, uint32_t kt, uint32_t pc, uint32_t nq, uint32_t fid_hi, bool wait_in0) {
    reconfig_data_format(w_cb, in0);
    if (fid_hi) {
        MATH((llk_math_matmul_init<MM_FID_HI, MM_THROTTLE>(in0, w_cb, 0, 2, rp)));
    } else {
        MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE>(in0, w_cb, 0, 2, rp)));
    }
    UNPACK((llk_unpack_AB_matmul_init(in0, w_cb, 0, 2, rp, kt)));
    const uint32_t pt = 2 * pc;
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(in0, rp * pc * (q + 1));
        }
        cb_wait_front(w_cb, pt);
        for (uint32_t k = 0; k < pc; ++k) {
            UNPACK((llk_unpack_AB_matmul(in0, w_cb, q * pc + k, 2 * k, 2, rp, kt)));
            if (fid_hi) {
                MATH((llk_math_matmul<MM_FID_HI, MM_THROTTLE>(0, 2, rp)));
            } else {
                MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE>(0, 2, rp)));
            }
        }
        cb_pop_front(w_cb, pt);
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
    if (o.epi == E_BIAS || o.epi == E_BIAS_GELU || o.epi == E_RES_BIAS) {
        load(P_S16, 0, 6);
        load(P_S16, 1, 7);
        for (uint32_t r = 0; r < rp; ++r) {
            fadd(2 * r, 6, 2 * r);
            fadd(2 * r + 1, 7, 2 * r + 1);
        }
        if (o.epi == E_BIAS_GELU) {
            pe_gelu_init();
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                pe_gelu(i);
            }
        }
    } else if (o.epi == E_ROPE && p < 36) {
        for (uint32_t r = 0; r < rp; ++r) {
            const uint32_t a = 2 * r, b = 2 * r + 1;
            load(P_S16, 4 * r + 1, 6);
            fmul(b, 6, 6);
            load(P_S16, 4 * r + 2, 7);
            fmul(b, 7, b);
            load(P_S16, 4 * r + 3, 7);
            fmul(a, 7, 7);
            fadd(b, 7, b);
            load(P_S16, 4 * r + 0, 7);
            fmul(a, 7, a);
            fadd(a, 6, a);
        }
    } else if (o.epi == E_GEGLU) {
        pe_gelu_init();
        for (uint32_t r = 0; r < rp; ++r) {
            pe_gelu(2 * r + 1);
        }
        for (uint32_t r = 0; r < rp; ++r) {
            fmul(2 * r, 2 * r + 1, 2 * r);
        }
    }
}

PE_OS void rope_rows(uint32_t r0, uint32_t nr) {
    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t a = 2 * (r - r0), b = a + 1;
        load(P_S16, 4 * r + 1, 6);
        fmul(b, 6, 6);
        load(P_S16, 4 * r + 2, 7);
        fmul(b, 7, b);
        load(P_S16, 4 * r + 3, 7);
        fmul(a, 7, 7);
        fadd(b, 7, b);
        load(P_S16, 4 * r + 0, 7);
        fmul(a, 7, a);
        fadd(a, 6, a);
    }
}

PE_OS void mm_rope_sub(const TOp& o, uint32_t w_cb, uint32_t p, bool first, uint32_t n16) {
    const uint32_t rp = o.rpb, kt = o.kt, nt = 2 * rp, ocb = out_cb(o, p);
    tile_regs_acquire();
    mm_k(P_IN0, w_cb, rp, kt, o.piece, kt / o.piece, o.fid_hi, first);
    tile_regs_commit();
    cb_reserve_back(P_PART, nt);
    tile_regs_wait();
    for (uint32_t i = 0; i < nt; ++i) {
        pack_to(i, P_PART, i);
    }
    tile_regs_release();
    cb_push_back(P_PART, nt);
    cb_wait_front(P_PART, nt);
    cb_reserve_back(ocb, nt);
    for (uint32_t r0 = 0; r0 < rp; r0 += 3) {
        const uint32_t nr = rp - r0 < 3 ? rp - r0 : 3;
        tile_regs_acquire();
        for (uint32_t i = 0; i < 2 * nr; ++i) {
            load(P_PART, 2 * r0 + i, i);
        }
        rope_rows(r0, nr);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 2 * nr; ++i) {
            pack_to(i, ocb, 2 * r0 + i);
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
        MATH((llk_math_matmul_init<MM_FID_HI, MM_THROTTLE>(in0, w_cb, 0, 2, nr)));
    } else {
        MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE>(in0, w_cb, 0, 2, nr)));
    }
    UNPACK((llk_unpack_AB_matmul_init(in0, w_cb, 0, 2, nr, kt)));
    for (uint32_t q = 0; q < nq; ++q) {
        if (wait_in0) {
            cb_wait_front(in0, rp * pc * (q + 1));
        }
        for (uint32_t k = 0; k < pc; ++k) {
            UNPACK((llk_unpack_AB_matmul(in0, w_cb, r0 * kt + q * pc + k, q * 2 * pc + 2 * k, 2, nr, kt)));
            if (fid_hi) {
                MATH((llk_math_matmul<MM_FID_HI, MM_THROTTLE>(0, 2, nr)));
            } else {
                MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE>(0, 2, nr)));
            }
        }
    }
}

PE_OS void mm_r_sub(const TOp& o, uint32_t w_cb, uint32_t p0, uint32_t npairs) {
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
                for (uint32_t i = 0; i < 2 * nr; ++i) {
                    load(P_S32, 2 * r0 + i, i);
                }
            }
            mm_k_rows(P_IN0, w_cb, rp, r0, nr, kt, pc, nq, o.fid_hi, s == 0 && r0 == 0);
            if (o.epi == E_ROPE && n16) {
                rope_rows(r0, nr);
            } else if (o.epi == E_GEGLU) {
                pe_gelu_init();
                for (uint32_t r = 0; r < nr; ++r) {
                    pe_gelu(2 * r + 1);
                }
                for (uint32_t r = 0; r < nr; ++r) {
                    fmul(2 * r, 2 * r + 1, 2 * r);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if (o.epi == E_GEGLU) {
                for (uint32_t r = 0; r < nr; ++r) {
                    pack_to(2 * r, ocb, r0 + r);
                }
            } else {
                for (uint32_t i = 0; i < 2 * nr; ++i) {
                    pack_to(i, ocb, 2 * r0 + i);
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
    cb_pop_front(P_IN0, rp * kt);
}

PE_OS void mm_s_sub(const TOp& o, uint32_t npairs) {
    const uint32_t rp = o.rpb, pc = o.piece, nq = o.kt / pc, pt = 2 * pc, nt = 2 * rp;
    for (uint32_t kb = 0; kb < nq; ++kb) {
        cb_wait_front(P_IN08, rp * pc);
        for (uint32_t s = 0; s < npairs; ++s) {
            const uint32_t src = kb == 0 ? P_S32 : P_PART, dst = kb + 1 == nq ? P_O32 : P_PART;
            cb_wait_front(src, nt);
            cb_wait_front(P_W8, pt);
            cb_reserve_back(dst, nt);
            for (uint32_t r0 = 0; r0 < rp; r0 += SUB_ROWS) {
                const uint32_t nr = rp - r0 < SUB_ROWS ? rp - r0 : SUB_ROWS;
                tile_regs_acquire();
                for (uint32_t i = 0; i < 2 * nr; ++i) {
                    load(src, 2 * r0 + i, i);
                }
                mm_k_rows(P_IN08, P_W8, rp, r0, nr, pc, pc, 1, o.fid_hi, false);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 2 * nr; ++i) {
                    pack_to(i, dst, 2 * r0 + i);
                }
                tile_regs_release();
            }
            cb_push_back(dst, nt);
            cb_pop_front(src, nt);
            cb_pop_front(P_W8, pt);
        }
        cb_pop_front(P_IN08, rp * pc);
    }
}

PE_OS void mm_r(const TOp& o, uint32_t w_cb, uint32_t p0, uint32_t npairs) {
    const uint32_t rp = o.rpb, kt = o.kt;
    for (uint32_t s = 0; s < npairs; ++s) {
        const uint32_t p = p0 + s;
        const uint32_t n16 = side16(o, p), n32 = side32(o);
        if (n16) {
            cb_wait_front(P_S16, n16);
        }
        if constexpr (ROW_SUB) {
            if (o.epi == E_ROPE && n16 && rp > 3) {
                mm_rope_sub(o, w_cb, p, s == 0, n16);
                continue;
            }
        }
        if (n32) {
            cb_wait_front(P_S32, n32);
        }
        tile_regs_acquire();
        if (o.epi == E_POS) {
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                load(P_S16, i, i);
            }
        } else if (n32) {
            for (uint32_t i = 0; i < 2 * rp; ++i) {
                load(P_S32, i, i);
            }
        }
        mm_k(P_IN0, w_cb, rp, kt, o.piece, kt / o.piece, o.fid_hi, s == 0);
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
        if (o.epi == E_GEGLU) {
            for (uint32_t r = 0; r < rp; ++r) {
                pack_to(2 * r, ocb, r);
            }
        } else {
            for (uint32_t i = 0; i < nout; ++i) {
                pack_to(i, ocb, i);
            }
        }
        tile_regs_release();
        cb_push_back(ocb, nout);
    }
    cb_pop_front(P_IN0, rp * kt);
}

NOINL void mm_s(const TOp& o, uint32_t npairs) {
    const uint32_t rp = o.rpb, pc = o.piece, nq = o.kt / pc, nt = 2 * rp;
    for (uint32_t kb = 0; kb < nq; ++kb) {
        cb_wait_front(P_IN08, rp * pc);
        for (uint32_t s = 0; s < npairs; ++s) {
            const uint32_t src = kb == 0 ? P_S32 : P_PART;
            cb_wait_front(src, nt);
            tile_regs_acquire();
            for (uint32_t i = 0; i < nt; ++i) {
                load(src, i, i);
            }
            mm_k(P_IN08, P_W8, rp, pc, pc, 1, o.fid_hi, false);
            tile_regs_commit();
            cb_pop_front(src, nt);
            const uint32_t dst = kb + 1 == nq ? P_O32 : P_PART;
            cb_reserve_back(dst, nt);
            tile_regs_wait();
            for (uint32_t i = 0; i < nt; ++i) {
                pack_to(i, dst, i);
            }
            tile_regs_release();
            cb_push_back(dst, nt);
        }
        cb_pop_front(P_IN08, rp * pc);
    }
}

PE_OS void run_mm(const TOp& o) {
    const uint32_t rp = o.rpb;
    if (o.mode == MM_S) {
        cb_point(P_IN08, o.a[OA_IN0], IN0_SLOTS * rp * o.piece, T8);
    } else {
        cb_point(P_IN0, o.a[OA_IN0], rp * o.kt, T16);
    }
    const uint32_t wcb = o.wbf16 ? P_W16 : P_W8;
    cb_point(wcb, o.a[OA_W], o.w_slots * 2 * o.piece, o.wbf16 ? T16 : T8);
    cb_point(P_S16, o.a[OA_S16], S16_PAGES, T16);
    cb_point(P_S32, o.a[OA_S32], 4 * rp, T32);
    cb_point(P_O16, o.a[OA_O16], 4 * rp, T16);
    cb_point(P_O8, o.a[OA_O8], 4 * rp, T8);
    cb_point(P_O32, o.a[OA_O32], 4 * rp, T32);
    if constexpr (RPB5) {
        if (rp > 4) {
            if (o.mode == MM_S) {
                cb_point(P_PART, o.a[OA_PART], 4 * 2 * rp, T32);
                mm_s_sub(o, o.np);
            } else {
                mm_r_sub(o, wcb, o.p0, o.np);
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
        mm_r(o, wcb, o.p0, o.np);
    }
}

ALWI void fpu_mul_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_mul(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}
ALWI void fpu_sub_init(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWSUB, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void fpu_sub(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ta, tb)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWSUB,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::HiFi4,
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
    mul_acc_init(P_X32, P_X32);
    for (uint32_t k = 0; k < w; ++k) {
        cb_wait_front(P_X32, k + 1);
        mul_acc(P_X32, P_X32, k, k, 0);
    }
    if (ln) {
        mm_init_f<MathFidelity::HiFi4>(P_X32, P_CONST);
        for (uint32_t k = 0; k < w; ++k) {
            mm_f<MathFidelity::HiFi4>(P_X32, P_CONST, k, PC_ONES, 1);
        }
    }
    tile_regs_commit();
    cb_reserve_back(P_O32, 2);
    tile_regs_wait();
    pack_to(0, P_O32, 0);
    pack_to(1, P_O32, 1);
    tile_regs_release();
    cb_push_back(P_O32, 2);
    cb_wait_front(P_R, 2 * ncg);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(P_R, P_CONST);
    for (uint32_t g = 0; g < ncg; ++g) {
        mm_f<MathFidelity::HiFi4>(P_R, P_CONST, 2 * g, PC_ONES, 0);
        if (ln) {
            mm_f<MathFidelity::HiFi4>(P_R, P_CONST, 2 * g + 1, PC_ONES, 1);
        }
    }
    fscale(0, inv_n);
    if (ln) {
        fscale(1, ONE_OVER_1152_32);
        fmul(1, 1, 2);
        fsub(0, 2, 0);
    }
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_pop_front(P_R, 2 * ncg);
    cb_reserve_back(P_SCR, 2);
    tile_regs_wait();
    pack_to(0, P_SCR, 0);
    pack_to(1, P_SCR, 1);
    tile_regs_release();
    cb_push_back(P_SCR, 2);
    cb_wait_front(P_SCR, 2);
    for (uint32_t k0 = 0; k0 < w; k0 += 3) {
        const uint32_t n = w - k0 < 3 ? w - k0 : 3;
        tile_regs_acquire();
        if (ln) {
            fpu_sub_init(P_X32, P_SCR);
            for (uint32_t j = 0; j < n; ++j) {
                fpu_sub(P_X32, P_SCR, k0 + j, 1, j);
            }
            reconfig_data_format_srca(P_SCR);
            copy_init(P_SCR);
            copy_tile(P_SCR, 0, 6);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < n; ++j) {
                mul_binary_tile(j, 6, j);
            }
        } else {
            fpu_mul_init(P_X32, P_SCR);
            for (uint32_t j = 0; j < n; ++j) {
                fpu_mul(P_X32, P_SCR, k0 + j, 0, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            cb_reserve_back(P_O16, 1);
            pack_to(j, P_O16, 0);
            cb_push_back(P_O16, 1);
        }
        tile_regs_release();
    }
    cb_pop_front(P_SCR, 2);
    cb_pop_front(P_X32, w);
}

PE_OS void run_norm(const TOp& o) {
    cb_point(P_X32, o.a[OA_X32], o.nk, T32);
    cb_point(P_O16, o.a[OA_O16], NORM_O16_PAGES, T16);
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

PE_HOT void flash_part(
    uint32_t kv_cb,
    uint32_t q_off,
    uint32_t dh,
    uint32_t t0,
    uint32_t n,
    uint32_t kv_v,
    bool mask,
    uint32_t ss_addr,
    bool single) {
    cb_point(P_SS, ss_addr, n, T16);
    cb_reserve_back(P_SS, n);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(P_Q, kv_cb, 1);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < dh; ++d) {
            mm_f<ATT_FID>(P_Q, kv_cb, q_off + d, (t0 + i) * dh + d, i);
        }
    }
    if (mask) {
        for (uint32_t i = 0; i < n; ++i) {
            load(P_MSK, t0 + i, 7);
            fadd(i, 7, i);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_to(i, P_SS, i);
    }
    tile_regs_release();
    cb_push_back(P_SS, n);
    cb_wait_front(P_SS, n);
    reconfig_data_format(P_SS, P_CONST);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(P_SS, P_CONST, P_M);
    cb_reserve_back(P_M, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(P_SS, P_CONST, i, PC_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, P_M, 0);
    tile_regs_release();
    reduce_uninit(P_SS);
    cb_push_back(P_M, 1);
    cb_wait_front(P_M, 1);
    if (!single) {
        reconfig_data_format(P_CONST, P_M);
        mul_bcast_cols_init(P_CONST, P_M);
        cb_reserve_back(P_PM, 1);
        tile_regs_acquire();
        mul_tiles_bcast_cols(P_CONST, P_M, PC_ONES, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, P_PM, 0);
        tile_regs_release();
        cb_push_back(P_PM, 1);
    }
    reconfig_data_format(P_SS, P_M);
    sub_bcast_cols_init(P_SS, P_M);
    pe_exp_init();
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; ++i) {
        sub_tiles_bcast_cols(P_SS, P_M, i, 0, i);
        pe_exp(i);
    }
    tile_regs_commit();
    cb_pop_front(P_SS, n);
    cb_reserve_back(P_SS, n);
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_to(i, P_SS, i);
    }
    tile_regs_release();
    cb_push_back(P_SS, n);
    cb_wait_front(P_SS, n);
    cb_pop_front(P_M, 1);
    const uint32_t ocb = single ? P_O16 : P_OP;
    cb_reserve_back(P_PL, 1);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(P_SS, P_CONST);
    for (uint32_t i = 0; i < n; ++i) {
        mm_f<MathFidelity::HiFi4>(P_SS, P_CONST, i, PC_ONES, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, P_PL, 0);
    tile_regs_release();
    cb_push_back(P_PL, 1);
    cb_reserve_back(ocb, dh);
    tile_regs_acquire();
    mm_init_f<ATT_FID>(P_SS, kv_cb);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < dh; ++d) {
            mm_f<ATT_FID>(P_SS, kv_cb, i, kv_v + (t0 + i) * dh + d, d);
        }
    }
    if (single) {
        cb_wait_front(P_PL, 1);
        load(P_PL, 0, dh);
        cb_pop_front(P_PL, 1);
        frecip(dh);
        for (uint32_t d = 0; d < dh; ++d) {
            fmul(d, dh, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < dh; ++d) {
        pack_to(d, ocb, d);
    }
    tile_regs_release();
    cb_push_back(ocb, dh);
    cb_pop_front(P_SS, n);
}

PE_HOT void merge_out(uint32_t np, uint32_t dh) {
    cb_wait_front(P_D, np);
    cb_reserve_back(P_O16, dh);
    tile_regs_acquire();
    mm_init_f<MathFidelity::HiFi4>(P_D, P_OP);
    for (uint32_t i = 0; i < np; ++i) {
        for (uint32_t d = 0; d < dh; ++d) {
            mm_f<MathFidelity::HiFi4>(P_D, P_OP, i, i * dh + d, d);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < dh; ++d) {
        pack_to(d, P_O16, d);
    }
    tile_regs_release();
    cb_push_back(P_O16, dh);
    cb_pop_front(P_D, np);
    cb_pop_front(P_OP, np * dh);
    cb_pop_front(P_PM, np);
    cb_pop_front(P_PL, np);
}

PE_HOT void merge_parts_spill(uint32_t np, uint32_t dh) {
    cb_wait_front(P_OP, np * dh);
    cb_wait_front(P_PM, np);
    cb_wait_front(P_PL, np);
    tile_regs_acquire();
    load(P_PM, 0, 0);
    for (uint32_t i = 1; i < np; ++i) {
        load(P_PM, i, 1);
        fmax(0, 1, 0);
    }
    for (uint32_t i = 0; i < np; ++i) {
        load(P_PM, i, 1 + i);
        fsub(1 + i, 0, 1 + i);
        fexp(1 + i);
    }
    tile_regs_commit();
    cb_reserve_back(P_PART, np);
    tile_regs_wait();
    for (uint32_t i = 0; i < np; ++i) {
        pack_to(1 + i, P_PART, i);
    }
    tile_regs_release();
    cb_push_back(P_PART, np);
    cb_wait_front(P_PART, np);
    cb_reserve_back(P_D, np);
    tile_regs_acquire();
    load(P_PL, 0, 0);
    load(P_PART, 0, 1);
    fmul(0, 1, 0);
    for (uint32_t i = 1; i < np; ++i) {
        load(P_PL, i, 7);
        load(P_PART, i, 1);
        fmul(7, 1, 7);
        fadd(0, 7, 0);
    }
    frecip(0);
    for (uint32_t i = 0; i < np; ++i) {
        load(P_PART, i, 1 + i);
    }
    for (uint32_t i = 0; i < np; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    load(P_CONST, PC_IDENT, 0);
    for (uint32_t i = 0; i < np; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < np; ++i) {
        pack_to(1 + i, P_D, i);
    }
    tile_regs_release();
    cb_push_back(P_D, np);
    cb_pop_front(P_PART, np);
    merge_out(np, dh);
}

PE_HOT void merge_parts(uint32_t np, uint32_t dh) {
    if constexpr (MERGE_SPILL) {
        merge_parts_spill(np, dh);
        return;
    }
    cb_wait_front(P_OP, np * dh);
    cb_wait_front(P_PM, np);
    cb_wait_front(P_PL, np);
    cb_reserve_back(P_D, np);
    tile_regs_acquire();
    load(P_PM, 0, 0);
    for (uint32_t i = 1; i < np; ++i) {
        load(P_PM, i, 1);
        fmax(0, 1, 0);
    }
    for (uint32_t i = 0; i < np; ++i) {
        load(P_PM, i, 1 + i);
        fsub(1 + i, 0, 1 + i);
        fexp(1 + i);
    }
    load(P_PL, 0, 0);
    fmul(0, 1, 0);
    for (uint32_t i = 1; i < np; ++i) {
        load(P_PL, i, 7);
        fmul(7, 1 + i, 7);
        fadd(0, 7, 0);
    }
    frecip(0);
    for (uint32_t i = 0; i < np; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    load(P_CONST, PC_IDENT, 0);
    for (uint32_t i = 0; i < np; ++i) {
        fmul(1 + i, 0, 1 + i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < np; ++i) {
        pack_to(1 + i, P_D, i);
    }
    tile_regs_release();
    cb_push_back(P_D, np);
    merge_out(np, dh);
}

PE_OS void run_attn(const TOp& o) {
    const bool v = o.what == W_VATTN;
    const uint32_t dh = v ? V_DH : S_DH, nk = v ? PTV : S_NK, ch = v ? V_CH : S_CH, np = (nk + ch - 1) / ch;
    const uint32_t kv_cb = v ? P_KV8 : P_KV16;
    const uint32_t qn = v ? 2 * V_DH : 3 * S_DH;
    cb_point(P_Q, o.a[OA_Q], qn, T16);
    if (v) {
        cb_point(P_KV8, o.a[OA_KV], 2 * PTV * V_DH, T8);
        cb_point(P_MSK, o.a[OA_MSK], PTV, T16);
    } else {
        cb_point(P_KV16, o.a[OA_KV], 2 * S_NK * S_DH, T16);
    }
    cb_point(P_SS, o.a[OA_SS], 8, T16);
    cb_point(P_M, o.a[OA_M], 1, T16);
    cb_point(P_OP, o.a[OA_OP], 2 * np * dh, T16);
    cb_point(P_PM, o.a[OA_PM], 2 * np, T16);
    cb_point(P_PL, o.a[OA_PL], 2 * np, T32);
    cb_point(P_D, o.a[OA_D], np, T32);
    cb_point(P_O16, o.a[OA_O16], 2 * dh, T16);
    cb_point(P_CONST, o.a[OA_CST], PC_N, T16);
    if constexpr (MERGE_SPILL) {
        if (v) {
            cb_point(P_PART, o.a[OA_PART], 8, T32);
        }
    }
    cb_wait_front(P_CONST, PC_N);
    if (v) {
        cb_wait_front(P_MSK, PTV);
    }
    const uint32_t kv_v = nk * dh;
    if (v) {
        cb_wait_front(kv_cb, 2 * nk * dh);
    }
    for (uint32_t it = 0; it < o.nitems; ++it) {
        uint32_t nr = 2;
        if (!v) {
            nr = ((o.it0 + it * NCORES) % (S_HEADS * 3)) % 3 < 2 ? 3 : 2;
        }
        cb_wait_front(P_Q, qn);
        if (!v) {
            cb_wait_front(kv_cb, 2 * nk * dh);
        }
        for (uint32_t h = 0; h < nr; ++h) {
            if (!v) {
                flash_part(kv_cb, h * dh, dh, 0, nk, kv_v, false, o.a[OA_SS], true);
                continue;
            }
            for (uint32_t t0 = 0; t0 < nk; t0 += ch) {
                const uint32_t n = nk - t0 < ch ? nk - t0 : ch;
                flash_part(kv_cb, h * dh, dh, t0, n, kv_v, v, o.a[OA_SS], false);
            }
            merge_parts(np, dh);
        }
        if (!v) {
            cb_pop_front(kv_cb, 2 * nk * dh);
        }
        cb_pop_front(P_Q, qn);
    }
    if (v) {
        cb_pop_front(kv_cb, 2 * nk * dh);
        cb_pop_front(P_MSK, PTV);
    }
    cb_pop_front(P_CONST, PC_N);
}

PE_OS void run_embed(const TOp& o) {
    cb_point(P_S16, o.a[OA_S16], 16, T16);
    cb_point(P_O32, o.a[OA_O32], 16, T32);
    cb_point(P_CONST, o.a[OA_CST], PC_N, T16);
    cb_wait_front(P_CONST, PC_N);
    for (uint32_t i = 0; i < o.nitems; ++i) {
        const uint32_t it = o.it0 + i * NCORES;
        const bool pad = it / 4 >= LT;
        if (!pad) {
            cb_wait_front(P_S16, 16);
        }
        for (uint32_t t = 0; t < 16; ++t) {
            tile_regs_acquire();
            if (!pad) {
                load(P_S16, t, 0);
                fscale(0, EMB_SCALE);
            } else {
                load(P_CONST, PC_ZERO, 0);
            }
            tile_regs_commit();
            cb_reserve_back(P_O32, 1);
            tile_regs_wait();
            pack_to(0, P_O32, 0);
            tile_regs_release();
            cb_push_back(P_O32, 1);
        }
        if (!pad) {
            cb_pop_front(P_S16, 16);
        }
    }
    cb_pop_front(P_CONST, PC_N);
}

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
