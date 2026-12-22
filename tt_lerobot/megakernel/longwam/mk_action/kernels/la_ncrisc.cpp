// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP) NCRISC (NoC 0):
//   - Zero DRAM activation traffic across all 30 layers x N Euler steps (M_T = 3, 80 tokens!)
//   - Direct 8-bank bfp8 weight reads across 24..96 parallel worker cores
//   - Reads runtime num_steps & deltas[0..15] from fixed-address CTRL_BUF -> ONE Metal trace!
#include "api/dataflow/dataflow_api.h"
#include "la_defs.hpp"

using namespace lw;
using namespace la;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
LW_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
LW_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t item, uint32_t item_bytes, uint32_t l1) {
    const uint32_t bank = item % N_BANKS;
    const uint32_t slot = item / N_BANKS;
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, cra(arena_arg) + reg_off + slot * item_bytes), l1, item_bytes);
}

FORCE_INLINE uint32_t s_addr(uint32_t w) { return cbase(CB_SYNC) + w * STRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* s_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_addr(w));
}
FORCE_INLINE uint32_t s_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *s_ptr(w);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}

struct NState {
    uint32_t stat = 0;
    uint32_t mr = 0;
    uint32_t kv_arr = 0;
    uint32_t part = 0;
    uint32_t bcast = 0;
    uint32_t gath = 0;
    uint32_t op_gen = 0;
};

LW_OS void push_opd(uint32_t kind, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    d[OD_KIND] = kind;
    d[OD_ARG0] = a0;
    d[OD_ARG1] = a1;
    d[OD_ARG2] = a2;
    d[OD_BASE] = A;
    cb_push_back(CB_OPD, 1);
}

LW_NOINL void sync_op(NState& st) {
    ++st.op_gen;
    *s_ptr(S_NCDONE) = st.op_gen;
    asm volatile("fence" ::: "memory");
    wait_ge(S_BRDONE, st.op_gen);
}

FORCE_INLINE uint32_t stepmod_page(uint32_t s, uint32_t l, uint32_t kind, uint32_t n) {
    return ((s * A_L + l) * 6 + kind) * A_D + n;
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t lin = rta(R_LIN);
    const bool is_hub = (lin == HUB_LIN);
    const bool is_hub2 = (lin == HUB2_LIN);
    const uint32_t A = cbase(CB_ARENA);

    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    // Load boot-resident constants, 1D RoPE (12t), masks (4t), core_xy (256B), CTRL_BUF (128B)
    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    cb_reserve_back(CB_ROPE, A_MT * 4);
    for (uint32_t i = 0; i < A_MT * 4; ++i) rdp(C_ROPE, T16, i, get_write_ptr(CB_ROPE) + i * T16);
    cb_reserve_back(CB_MSK, 4);
    for (uint32_t i = 0; i < 4; ++i) rdp(C_MSK, T16, i, get_write_ptr(CB_MSK) + i * T16);
    rdp(C_COREXY, 256, 0, cbase(CB_SYNC) + COREXY_OFF);
    rdp(C_CTRL, 128, 0, cbase(CB_SYNC) + CTRL_OFF);
    if (lin == 0) {
        cb_point(CB_PART, A + EH_O32, A_MT, T32);
        cb_reserve_back(CB_PART, A_MT);
        const uint32_t dst = get_write_ptr(CB_PART);
        for (uint32_t r = 0; r < A_MT; ++r) rdp(C_NOISE, T32, r, dst + r * T32);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N);
    cb_push_back(CB_ROPE, A_MT * 4);
    cb_push_back(CB_MSK, 4);
    if (lin == 0) cb_push_back(CB_PART, A_MT);

    NState st;
    sync_op(st);

    const volatile tt_l1_ptr uint32_t* ctrl =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + CTRL_OFF);
    const uint32_t num_steps = ctrl[0];
    const uint32_t enc_b_off = A_L * VL_STRIDE;
    const uint32_t head_b_off = enc_b_off + A_D;

    for (uint32_t s = 0; s < num_steps; ++s) {
        const uint32_t delta_bits = ctrl[1 + s];

        // ---- Step op 0: A_ENC ----
        if (lin == 0) {
            push_opd(A_ENC, 1, (s > 0) ? 1 : 0, 0, A);
        } else if (lin < A_D) {
            push_opd(A_ENC, 0, (s > 0) ? 1 : 0, 0, A);
        } else {
            push_opd(OP_NOP, 0, 0, 0, A);
        }
        if (lin < A_D) {
            cb_point(CB_W16, A + EH_W, 1, T16);
            cb_point(CB_S16, A + EH_S16, 1, T16);
            cb_reserve_back(CB_W16, 1);
            cb_reserve_back(CB_S16, 1);
            rdp(C_WENC, T16, lin, get_write_ptr(CB_W16));
            rdp(C_VEC, T16, enc_b_off + lin, get_write_ptr(CB_S16));
            noc_async_read_barrier();
            cb_push_back(CB_W16, 1);
            cb_push_back(CB_S16, 1);
            ++st.bcast;
            wait_ge(S_BCAST, st.bcast);
            cb_point(CB_ACT, A, A_MT, T16);
            cb_reserve_back(CB_ACT, A_MT);
            cb_push_back(CB_ACT, A_MT);
        }
        sync_op(st);

        // ---- 30 ActionExpert layers ----
        for (uint32_t l = 0; l < A_L; ++l) {
            const uint32_t we_arg = C_WE0 + l;
            const uint32_t vbase = l * VL_STRIDE;

            auto do_norm = [&](uint32_t mode) {
                if (lin < A_D) {
                    push_opd(A_NORM, 0, 0, 0, A);
                    cb_point(CB_S16, A + AN_S16, 2, T16);
                    cb_reserve_back(CB_S16, 2);
                    const uint32_t sd = get_write_ptr(CB_S16);
                    if (mode == 0) {
                        rdp(C_STEPMOD, T16, stepmod_page(s, l, 0, lin), sd);
                        rdp(C_STEPMOD, T16, stepmod_page(s, l, 1, lin), sd + T16);
                    } else if (mode == 1) {
                        rdp(C_VEC, T16, vbase + VL_N2_W + lin, sd);
                        rdp(C_VEC, T16, vbase + VL_N2_B + lin, sd + T16);
                    } else {
                        rdp(C_STEPMOD, T16, stepmod_page(s, l, 3, lin), sd);
                        rdp(C_STEPMOD, T16, stepmod_page(s, l, 4, lin), sd + T16);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_S16, 2);
                    cb_point(CB_MR, A + AN_MR, A_MT * 2, T32);
                    cb_reserve_back(CB_MR, A_MT * 2);
                    ++st.mr;
                    wait_ge(S_MR, st.mr);
                    cb_push_back(CB_MR, A_MT * 2);
                } else if (is_hub) {
                    push_opd(A_NORM, 1, 0, 0, A);
                    cb_point(CB_STAT, A + AN_HUB_STAT, A_D * A_MT * 2, T32);
                    cb_reserve_back(CB_STAT, A_D * A_MT * 2);
                    st.stat += A_D;
                    wait_ge(S_STAT, st.stat);
                    cb_push_back(CB_STAT, A_D * A_MT * 2);
                } else {
                    push_opd(OP_NOP, 0, 0, 0, A);
                }
                sync_op(st);
            };

            // 1. norm1 + mod_msa -> XN [3, 32] at A
            do_norm(0);

            // 2. A_SA_ALL: 72 cores Q/K/V + 2-Hub RMSNorm + 1D RoPE + 23-tile Mixed Attention -> CTX at A!
            if (lin < 72) {
                const uint32_t role = lin / 24;
                const uint32_t h = lin - role * 24;
                push_opd(A_SA_ALL, role, 0, 0, A);

                cb_point(CB_ACT, A, A_MT * A_D, T16);
                cb_reserve_back(CB_ACT, A_MT * A_D);
                cb_push_back(CB_ACT, A_MT * A_D);

                cb_point(CB_W8, A + AA_W8, 128, T8);
                const uint32_t s16_n = (role < 2) ? 8 : 4;
                cb_point(CB_S16, A + AA_S16, s16_n, T16);
                cb_reserve_back(CB_W8, 128);
                cb_reserve_back(CB_S16, s16_n);
                rd_bank(we_arg, OFF_SA_QKV, lin, 128 * T8, get_write_ptr(CB_W8));
                const uint32_t sd = get_write_ptr(CB_S16);
                const uint32_t b_off = vbase + VL_SA_QKV_B + role * A_ATT + h * 4;
                for (uint32_t d = 0; d < 4; ++d) rdp(C_VEC, T16, b_off + d, sd + d * T16);
                if (role < 2) {
                    const uint32_t nw_off = vbase + ((role == 0) ? VL_SA_NQ : VL_SA_NK) + h * 4;
                    for (uint32_t d = 0; d < 4; ++d) rdp(C_VEC, T16, nw_off + d, sd + (4 + d) * T16);
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, 128);
                cb_push_back(CB_S16, s16_n);

                if (role < 2) {
                    cb_point(CB_MR, A + AA_MR, A_MT, T32);
                    cb_reserve_back(CB_MR, A_MT);
                    ++st.mr;
                    wait_ge(S_MR, st.mr);
                    cb_push_back(CB_MR, A_MT);
                }
                if (role == SA_ROLE_Q) {
                    // Read 20 video KV tiles from DRAM into slots 0..79, wait for K_a & V_a at slots 80..91!
                    cb_point(CB_K, A + AA_K, KV_MIX * 4, T16);
                    cb_point(CB_V, A + AA_V, KV_MIX * 4, T16);
                    cb_reserve_back(CB_K, KV_MIX * 4);
                    cb_reserve_back(CB_V, KV_MIX * 4);
                    const uint32_t kl1 = get_write_ptr(CB_K);
                    const uint32_t vl1 = get_write_ptr(CB_V);
                    for (uint32_t kt = 0; kt < KV_VID; ++kt) {
                        for (uint32_t d = 0; d < 4; ++d) {
                            const uint32_t pg = (l * KV_VID + kt) * A_ATT + h * 4 + d;
                            rdp(C_KV_ALL, T16, pg, kl1 + (kt * 4 + d) * T16);
                            rdp(C_VV_ALL, T16, pg, vl1 + (kt * 4 + d) * T16);
                        }
                    }
                    noc_async_read_barrier();
                    st.kv_arr += 2;
                    wait_ge(S_KV_ARR, st.kv_arr);
                    cb_push_back(CB_K, KV_MIX * 4);
                    cb_push_back(CB_V, KV_MIX * 4);
                }
            } else if (is_hub || is_hub2) {
                push_opd(A_SA_ALL, is_hub ? SA_ROLE_HQ : SA_ROLE_HK, 0, 0, A);
                cb_point(CB_STAT, A + AA_H_STAT, A_H * A_MT, T32);
                cb_reserve_back(CB_STAT, A_H * A_MT);
                st.stat += A_H;
                wait_ge(S_STAT, st.stat);
                cb_push_back(CB_STAT, A_H * A_MT);
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);

            // 3. A_O_PROJ (self_attn.o, 3x32 split-K, gated)
            if (lin < 96) {
                const uint32_t kg = lin / A_D;
                const uint32_t n = lin - kg * A_D;
                push_opd(A_O_PROJ, kg, 1, 0, A);
                cb_point(CB_ACT, A + kg * A_MT * 32 * T16, A_MT * 32, T16);
                cb_reserve_back(CB_ACT, A_MT * 32);
                cb_push_back(CB_ACT, A_MT * 32);

                cb_point(CB_W8, A + AO_W8, 32, T8);
                cb_reserve_back(CB_W8, 32);
                rd_bank(we_arg, OFF_SA_O, lin, 32 * T8, get_write_ptr(CB_W8));
                if (kg == 0) {
                    cb_point(CB_S16, A + AO_S16, 2, T16);
                    cb_reserve_back(CB_S16, 2);
                    const uint32_t sd = get_write_ptr(CB_S16);
                    rdp(C_VEC, T16, vbase + VL_SA_O_B + n, sd);
                    rdp(C_STEPMOD, T16, stepmod_page(s, l, 2, n), sd + T16);
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, 32);
                if (kg == 0) {
                    cb_push_back(CB_S16, 2);
                    cb_point(CB_PART, A + AO_PART, 2 * A_MT, T32);
                    cb_reserve_back(CB_PART, 2 * A_MT);
                    st.part += 2;
                    wait_ge(S_PART, st.part);
                    cb_push_back(CB_PART, 2 * A_MT);
                }
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);

            // 4. norm2 (affine) -> XN
            do_norm(1);

            // 5. A_CA_ALL (24 cores + Hub) -> CTX
            if (lin < A_H) {
                const uint32_t h = lin;
                push_opd(A_CA_ALL, 0, 0, 0, A);
                cb_point(CB_ACT, A, A_MT * A_D, T16);
                cb_reserve_back(CB_ACT, A_MT * A_D);
                cb_push_back(CB_ACT, A_MT * A_D);

                cb_point(CB_W8, A + AA_W8, 128, T8);
                cb_point(CB_S16, A + AA_S16, 8, T16);
                cb_reserve_back(CB_W8, 128);
                cb_reserve_back(CB_S16, 8);
                rd_bank(we_arg, OFF_CA_Q, h, 128 * T8, get_write_ptr(CB_W8));
                const uint32_t sd = get_write_ptr(CB_S16);
                for (uint32_t d = 0; d < 4; ++d) {
                    rdp(C_VEC, T16, vbase + VL_CA_Q_B + h * 4 + d, sd + d * T16);
                    rdp(C_VEC, T16, vbase + VL_CA_NQ + h * 4 + d, sd + (4 + d) * T16);
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, 128);
                cb_push_back(CB_S16, 8);

                cb_point(CB_K, A + AA_K, KV_CTX * 4, T16);
                cb_point(CB_V, A + AA_V, KV_CTX * 4, T16);
                cb_reserve_back(CB_K, KV_CTX * 4);
                cb_reserve_back(CB_V, KV_CTX * 4);
                const uint32_t kl1 = get_write_ptr(CB_K);
                const uint32_t vl1 = get_write_ptr(CB_V);
                for (uint32_t kt = 0; kt < KV_CTX; ++kt) {
                    for (uint32_t d = 0; d < 4; ++d) {
                        const uint32_t pg = (l * KV_CTX + kt) * A_ATT + h * 4 + d;
                        rdp(C_KAC_ALL, T16, pg, kl1 + (kt * 4 + d) * T16);
                        rdp(C_VAC_ALL, T16, pg, vl1 + (kt * 4 + d) * T16);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_K, KV_CTX * 4);
                cb_push_back(CB_V, KV_CTX * 4);

                cb_point(CB_MR, A + AA_MR, A_MT, T32);
                cb_reserve_back(CB_MR, A_MT);
                ++st.mr;
                wait_ge(S_MR, st.mr);
                cb_push_back(CB_MR, A_MT);
            } else if (is_hub) {
                push_opd(A_CA_ALL, 1, 0, 0, A);
                cb_point(CB_STAT, A + AA_H_STAT, A_H * A_MT, T32);
                cb_reserve_back(CB_STAT, A_H * A_MT);
                st.stat += A_H;
                wait_ge(S_STAT, st.stat);
                cb_push_back(CB_STAT, A_H * A_MT);
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);

            // 6. A_O_PROJ (cross_attn.o, 3x32 split-K, ungated)
            if (lin < 96) {
                const uint32_t kg = lin / A_D;
                const uint32_t n = lin - kg * A_D;
                push_opd(A_O_PROJ, kg, 0, 0, A);
                cb_point(CB_ACT, A + kg * A_MT * 32 * T16, A_MT * 32, T16);
                cb_reserve_back(CB_ACT, A_MT * 32);
                cb_push_back(CB_ACT, A_MT * 32);

                cb_point(CB_W8, A + AO_W8, 32, T8);
                cb_reserve_back(CB_W8, 32);
                rd_bank(we_arg, OFF_CA_O, lin, 32 * T8, get_write_ptr(CB_W8));
                if (kg == 0) {
                    cb_point(CB_S16, A + AO_S16, 1, T16);
                    cb_reserve_back(CB_S16, 1);
                    rdp(C_VEC, T16, vbase + VL_CA_O_B + n, get_write_ptr(CB_S16));
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, 32);
                if (kg == 0) {
                    cb_push_back(CB_S16, 1);
                    cb_point(CB_PART, A + AO_PART, 2 * A_MT, T32);
                    cb_reserve_back(CB_PART, 2 * A_MT);
                    st.part += 2;
                    wait_ge(S_PART, st.part);
                    cb_push_back(CB_PART, 2 * A_MT);
                }
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);

            // 7. norm3 + mod_mlp -> XN
            do_norm(2);

            // 8. A_FF0 (64 cores) -> H
            if (lin < 64) {
                push_opd(A_FF0, 0, 0, 0, A);
                cb_point(CB_ACT, A, A_MT * A_D, T16);
                cb_reserve_back(CB_ACT, A_MT * A_D);
                cb_push_back(CB_ACT, A_MT * A_D);

                cb_point(CB_W8, A + AF0_W8, 64, T8);
                cb_point(CB_S16, A + AF0_S16, 2, T16);
                cb_reserve_back(CB_W8, 64);
                cb_reserve_back(CB_S16, 2);
                rd_bank(we_arg, OFF_FF0, lin, 64 * T8, get_write_ptr(CB_W8));
                const uint32_t sd = get_write_ptr(CB_S16);
                rdp(C_VEC, T16, vbase + VL_FF0_B + 2 * lin + 0, sd);
                rdp(C_VEC, T16, vbase + VL_FF0_B + 2 * lin + 1, sd + T16);
                noc_async_read_barrier();
                cb_push_back(CB_W8, 64);
                cb_push_back(CB_S16, 2);
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);

            // 9. A_FF2 (2x32 split-K)
            if (lin < 64) {
                const uint32_t kg = lin / A_D;
                const uint32_t n = lin - kg * A_D;
                push_opd(A_FF2, kg, 0, 0, A);
                cb_point(CB_ACT, A + kg * A_MT * 64 * T16, A_MT * 64, T16);
                cb_reserve_back(CB_ACT, A_MT * 64);
                cb_push_back(CB_ACT, A_MT * 64);

                cb_point(CB_W8, A + AF2_W8, 64, T8);
                cb_reserve_back(CB_W8, 64);
                rd_bank(we_arg, OFF_FF2, lin, 64 * T8, get_write_ptr(CB_W8));
                if (kg == 0) {
                    cb_point(CB_S16, A + AF2_S16, 2, T16);
                    cb_reserve_back(CB_S16, 2);
                    const uint32_t sd = get_write_ptr(CB_S16);
                    rdp(C_VEC, T16, vbase + VL_FF2_B + n, sd);
                    rdp(C_STEPMOD, T16, stepmod_page(s, l, 5, n), sd + T16);
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, 64);
                if (kg == 0) {
                    cb_push_back(CB_S16, 2);
                    cb_point(CB_PART, A + AF2_PART, A_MT, T32);
                    cb_reserve_back(CB_PART, A_MT);
                    st.part += 1;
                    wait_ge(S_PART, st.part);
                    cb_push_back(CB_PART, A_MT);
                }
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);
        }

        // ---- Step op final: A_HEAD ----
        if (lin == 0) {
            push_opd(A_HEAD, 1, delta_bits, (s + 1 == num_steps) ? 1 : 0, A);
            cb_point(CB_W16, A + EH_W, A_D, T16);
            cb_point(CB_S16, A + EH_S16, 1, T16);
            cb_reserve_back(CB_W16, A_D);
            cb_reserve_back(CB_S16, 1);
            const uint32_t wd = get_write_ptr(CB_W16);
            for (uint32_t k = 0; k < A_D; ++k) rdp(C_WHEAD, T16, k, wd + k * T16);
            rdp(C_VEC, T16, head_b_off, get_write_ptr(CB_S16));
            noc_async_read_barrier();
            cb_push_back(CB_W16, A_D);
            cb_push_back(CB_S16, 1);
            st.gath += A_D;
            wait_ge(S_GATH, st.gath);
            cb_point(CB_ACT, A, A_MT * A_D, T16);
            cb_reserve_back(CB_ACT, A_MT * A_D);
            cb_push_back(CB_ACT, A_MT * A_D);
        } else if (lin < A_D) {
            push_opd(A_HEAD, 0, 0, 0, A);
        } else {
            push_opd(OP_NOP, 0, 0, 0, A);
        }
        sync_op(st);
    }

    push_opd(OP_DONE, 0, 0, 0, A);
}
