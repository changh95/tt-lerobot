// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (FASTWAM_ACTION_LOOP) NCRISC (NoC 0):
//   - Zero DRAM activation reads across all 30 layers x N Euler steps!
//   - Direct 8-bank bfp8 weight reads across 24..96 parallel worker cores
//   - Synchronizes Hub-gathered & multicast activations (CB_XN, CB_CTX, CB_H) and L1 handoffs
#include "api/dataflow/dataflow_api.h"
#include "fa_defs.hpp"

using namespace fw;
using namespace fa;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
FW_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
FW_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t item, uint32_t item_bytes, uint32_t l1) {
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

FW_OS void push_opd(uint32_t kind, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    d[OD_KIND] = kind;
    d[OD_ARG0] = a0;
    d[OD_ARG1] = a1;
    d[OD_ARG2] = a2;
    d[OD_BASE] = A;
    cb_push_back(CB_OPD, 1);
}

FW_NOINL void sync_op(NState& st) {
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
    const uint32_t num_steps = cra(C_NUM_STEPS);
    const uint32_t A = cbase(CB_ARENA);
    const uint32_t XN_BASE = cbase(CB_XN);
    const uint32_t CTX_BASE = cbase(CB_CTX);
    const uint32_t H_BASE = cbase(CB_H);

    // Wait for BRISC to clear CB_SYNC
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    // Load boot-resident constants, 1D RoPE (4t), masks (2t), core_xy (256 B)
    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    cb_reserve_back(CB_ROPE, 4);
    for (uint32_t i = 0; i < 4; ++i) rdp(C_ROPE, T16, i, get_write_ptr(CB_ROPE) + i * T16);
    cb_reserve_back(CB_MSK, 2);
    for (uint32_t i = 0; i < 2; ++i) rdp(C_MSK, T16, i, get_write_ptr(CB_MSK) + i * T16);
    rdp(C_COREXY, 256, 0, cbase(CB_SYNC) + COREXY_OFF);
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N);
    cb_push_back(CB_ROPE, 4);
    cb_push_back(CB_MSK, 2);

    // Signal BRISC boot complete
    NState st;
    sync_op(st);

    const uint32_t enc_b_off = A_L * VL_STRIDE;
    const uint32_t head_b_off = enc_b_off + A_D;

    for (uint32_t s = 0; s < num_steps; ++s) {
        const uint32_t delta_bits = cra(C_DELTA0 + s);

        // ---- Step op 0: A_ENC ----
        if (lin == 0) {
            push_opd(A_ENC, 1, (s == 0) ? 1 : 0, 0, A);
            if (s == 0) {
                cb_point(CB_MR, A + EH_NOISE, 1, T32);
                cb_reserve_back(CB_MR, 1);
                rdp(C_NOISE, T32, 0, get_write_ptr(CB_MR));
                noc_async_read_barrier();
                cb_push_back(CB_MR, 1);
            }
        } else if (lin < A_D) {
            push_opd(A_ENC, 0, 0, 0, A);
        } else {
            push_opd(OP_NOP, 0, 0, 0, A);
        }
        // Wait for core 0 BRISC to multicast x_t bf16 into CB_XN[0]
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
            cb_point(CB_XN, XN_BASE, 1, T16);
            cb_reserve_back(CB_XN, 1);
            cb_push_back(CB_XN, 1);
        }
        sync_op(st);

        // ---- 30 ActionDiT layers ----
        for (uint32_t l = 0; l < A_L; ++l) {
            const uint32_t we_arg = C_WE0 + l;
            const uint32_t vbase = l * VL_STRIDE;

            // Helper lambda for A_NORM (mode 0 = norm1+mod_msa, mode 1 = norm3_aff, mode 2 = norm2+mod_mlp)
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
                        rdp(C_VEC, T16, vbase + VL_N3_W + lin, sd);
                        rdp(C_VEC, T16, vbase + VL_N3_B + lin, sd + T16);
                    } else {
                        rdp(C_STEPMOD, T16, stepmod_page(s, l, 3, lin), sd);
                        rdp(C_STEPMOD, T16, stepmod_page(s, l, 4, lin), sd + T16);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_S16, 2);
                    // Wait for Hub to broadcast [mu, rstd] into A + AN_MR
                    cb_point(CB_MR, A + AN_MR, 2, T32);
                    cb_reserve_back(CB_MR, 2);
                    ++st.mr;
                    wait_ge(S_MR, st.mr);
                    cb_push_back(CB_MR, 2);
                } else if (is_hub) {
                    push_opd(A_NORM, 1, 0, 0, A);
                    cb_point(CB_STAT, A + AN_HUB_STAT, A_D * 2, T32);
                    cb_reserve_back(CB_STAT, A_D * 2);
                    st.stat += A_D;
                    wait_ge(S_STAT, st.stat);
                    cb_push_back(CB_STAT, A_D * 2);
                } else {
                    push_opd(OP_NOP, 0, 0, 0, A);
                }
                sync_op(st);
            };

            // 1. A_NORM (norm1 + mod_msa -> CB_XN on all cores!)
            do_norm(0);

            // 2. A_SA_ALL: 72 cores Q/K/V + 2-Hub RMSNorm + 1D RoPE + 24 cores Mixed Attention -> Hub mcast CB_CTX!
            if (lin < 72) {
                const uint32_t role = lin / 24;  // 0=Q, 1=K, 2=V
                const uint32_t h = lin - role * 24;
                push_opd(A_SA_ALL, role, 0, 0, A);

                // CB_XN already holds 32 bf16 tiles from Hub multicast! Expose to TRISC:
                cb_point(CB_XN, XN_BASE, A_D, T16);
                cb_reserve_back(CB_XN, A_D);
                cb_push_back(CB_XN, A_D);

                // Read 128 bfp8 weight tiles + bias[4] (+ norm_w[4] for Q/K)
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
                    // Wait for Hub (Q) or Hub2 (K) rstd broadcast -> A + AA_MR
                    cb_point(CB_MR, A + AA_MR, 1, T32);
                    cb_reserve_back(CB_MR, 1);
                    ++st.mr;
                    wait_ge(S_MR, st.mr);
                    cb_push_back(CB_MR, 1);
                }
                if (role == SA_ROLE_Q) {
                    // Read Video K_v[l, 0..3, h] (16t) and V_v[l, 0..3, h] (16t) from DRAM into slots 0..15,
                    // then wait for K_a[h] & V_a[h] to arrive at slots 16..19!
                    cb_point(CB_K, A + AA_K, 20, T16);
                    cb_point(CB_V, A + AA_V, 20, T16);
                    cb_reserve_back(CB_K, 20);
                    cb_reserve_back(CB_V, 20);
                    const uint32_t kl1 = get_write_ptr(CB_K);
                    const uint32_t vl1 = get_write_ptr(CB_V);
                    for (uint32_t kt = 0; kt < 4; ++kt) {
                        for (uint32_t d = 0; d < 4; ++d) {
                            const uint32_t pg = (l * 4 + kt) * 96 + h * 4 + d;
                            rdp(C_KV_ALL, T16, pg, kl1 + (kt * 4 + d) * T16);
                            rdp(C_VV_ALL, T16, pg, vl1 + (kt * 4 + d) * T16);
                        }
                    }
                    noc_async_read_barrier();
                    st.kv_arr += 2;
                    wait_ge(S_KV_ARR, st.kv_arr);
                    cb_push_back(CB_K, 20);
                    cb_push_back(CB_V, 20);
                }
            } else if (is_hub || is_hub2) {
                push_opd(A_SA_ALL, is_hub ? SA_ROLE_HQ : SA_ROLE_HK, 0, 0, A);
                cb_point(CB_STAT, A + AA_H_STAT, A_H, T32);
                cb_reserve_back(CB_STAT, A_H);
                st.stat += A_H;
                wait_ge(S_STAT, st.stat);
                cb_push_back(CB_STAT, A_H);
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);

            // 3. A_O_PROJ (self_attn.o, 96 cores = 3x32 split-K, gated by gate_msa)
            if (lin < 96) {
                const uint32_t kg = lin / A_D;  // 0, 1, 2
                const uint32_t n = lin - kg * A_D;
                push_opd(A_O_PROJ, kg, 1 /*gated*/, 0, A);
                // Expose this core's 32-tile K-slice of CB_CTX:
                cb_point(CB_CTX, CTX_BASE + kg * 32 * T16, 32, T16);
                cb_reserve_back(CB_CTX, 32);
                cb_push_back(CB_CTX, 32);

                cb_point(CB_W8, A + AM_W8, 32, T8);
                cb_reserve_back(CB_W8, 32);
                rd_bank(we_arg, OFF_SA_O, lin, 32 * T8, get_write_ptr(CB_W8));
                if (kg == 0) {
                    cb_point(CB_S16, A + AM_S16, 2, T16);
                    cb_reserve_back(CB_S16, 2);
                    const uint32_t sd = get_write_ptr(CB_S16);
                    rdp(C_VEC, T16, vbase + VL_SA_O_B + n, sd);
                    rdp(C_STEPMOD, T16, stepmod_page(s, l, 2, n), sd + T16);
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, 32);
                if (kg == 0) {
                    cb_push_back(CB_S16, 2);
                    cb_point(CB_PART, A + AM_PART, 2, T32);
                    cb_reserve_back(CB_PART, 2);
                    st.part += 2;
                    wait_ge(S_PART, st.part);
                    cb_push_back(CB_PART, 2);
                }
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);

            // 4. A_NORM (norm3 affine -> CB_XN on all cores!)
            do_norm(1);

            // 5. A_CA_ALL: 24 cores cross_attn.q + Hub Q RMSNorm + 24 cores Cross Attn (K_ac, V_ac) -> Hub mcast CB_CTX!
            if (lin < A_H) {
                const uint32_t h = lin;
                push_opd(A_CA_ALL, 0, 0, 0, A);
                cb_point(CB_XN, XN_BASE, A_D, T16);
                cb_reserve_back(CB_XN, A_D);
                cb_push_back(CB_XN, A_D);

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

                // Read precomputed K_ac[l, 0..4, h] (20t) & V_ac[l, 0..4, h] (20t) while waiting for Hub rstd!
                cb_point(CB_K, A + AA_K, 20, T16);
                cb_point(CB_V, A + AA_V, 20, T16);
                cb_reserve_back(CB_K, 20);
                cb_reserve_back(CB_V, 20);
                const uint32_t kl1 = get_write_ptr(CB_K);
                const uint32_t vl1 = get_write_ptr(CB_V);
                for (uint32_t kt = 0; kt < 5; ++kt) {
                    for (uint32_t d = 0; d < 4; ++d) {
                        const uint32_t pg = (l * 5 + kt) * 96 + h * 4 + d;
                        rdp(C_KAC_ALL, T16, pg, kl1 + (kt * 4 + d) * T16);
                        rdp(C_VAC_ALL, T16, pg, vl1 + (kt * 4 + d) * T16);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_K, 20);
                cb_push_back(CB_V, 20);

                cb_point(CB_MR, A + AA_MR, 1, T32);
                cb_reserve_back(CB_MR, 1);
                ++st.mr;
                wait_ge(S_MR, st.mr);
                cb_push_back(CB_MR, 1);
            } else if (is_hub) {
                push_opd(A_CA_ALL, 1, 0, 0, A);
                cb_point(CB_STAT, A + AA_H_STAT, A_H, T32);
                cb_reserve_back(CB_STAT, A_H);
                st.stat += A_H;
                wait_ge(S_STAT, st.stat);
                cb_push_back(CB_STAT, A_H);
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);

            // 6. A_O_PROJ (cross_attn.o, 96 cores = 3x32 split-K, ungated!)
            if (lin < 96) {
                const uint32_t kg = lin / A_D;
                const uint32_t n = lin - kg * A_D;
                push_opd(A_O_PROJ, kg, 0 /*ungated*/, 0, A);
                cb_point(CB_CTX, CTX_BASE + kg * 32 * T16, 32, T16);
                cb_reserve_back(CB_CTX, 32);
                cb_push_back(CB_CTX, 32);

                cb_point(CB_W8, A + AM_W8, 32, T8);
                cb_reserve_back(CB_W8, 32);
                rd_bank(we_arg, OFF_CA_O, lin, 32 * T8, get_write_ptr(CB_W8));
                if (kg == 0) {
                    cb_point(CB_S16, A + AM_S16, 1, T16);
                    cb_reserve_back(CB_S16, 1);
                    rdp(C_VEC, T16, vbase + VL_CA_O_B + n, get_write_ptr(CB_S16));
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, 32);
                if (kg == 0) {
                    cb_push_back(CB_S16, 1);
                    cb_point(CB_PART, A + AM_PART, 2, T32);
                    cb_reserve_back(CB_PART, 2);
                    st.part += 2;
                    wait_ge(S_PART, st.part);
                    cb_push_back(CB_PART, 2);
                }
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);

            // 7. A_NORM (norm2 + mod_mlp -> CB_XN on all cores!)
            do_norm(2);

            // 8. A_FF0 (64 cores, 2 N-tiles/core, bias + fast_gelu -> Hub gather & mcast CB_H!)
            if (lin < 64) {
                push_opd(A_FF0, 0, 0, 0, A);
                cb_point(CB_XN, XN_BASE, A_D, T16);
                cb_reserve_back(CB_XN, A_D);
                cb_push_back(CB_XN, A_D);

                cb_point(CB_W8, A + AM_W8, 64, T8);
                cb_point(CB_S16, A + AM_S16, 2, T16);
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

            // 9. A_FF2 (64 cores = 2x32 split-K, bias + gate_mlp -> CB_XRES!)
            if (lin < 64) {
                const uint32_t kg = lin / A_D;  // 0 or 1
                const uint32_t n = lin - kg * A_D;
                push_opd(A_FF2, kg, 0, 0, A);
                cb_point(CB_H, H_BASE + kg * 64 * T16, 64, T16);
                cb_reserve_back(CB_H, 64);
                cb_push_back(CB_H, 64);

                cb_point(CB_W8, A + AM_W8, 64, T8);
                cb_reserve_back(CB_W8, 64);
                rd_bank(we_arg, OFF_FF2, lin, 64 * T8, get_write_ptr(CB_W8));
                if (kg == 0) {
                    cb_point(CB_S16, A + AM_S16, 2, T16);
                    cb_reserve_back(CB_S16, 2);
                    const uint32_t sd = get_write_ptr(CB_S16);
                    rdp(C_VEC, T16, vbase + VL_FF2_B + n, sd);
                    rdp(C_STEPMOD, T16, stepmod_page(s, l, 5, n), sd + T16);
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, 64);
                if (kg == 0) {
                    cb_push_back(CB_S16, 2);
                    cb_point(CB_PART, A + AM_PART, 1, T32);
                    cb_reserve_back(CB_PART, 1);
                    st.part += 1;
                    wait_ge(S_PART, st.part);
                    cb_push_back(CB_PART, 1);
                }
            } else {
                push_opd(OP_NOP, 0, 0, 0, A);
            }
            sync_op(st);
        }  // end 30 layers

        // ---- Step op final: A_HEAD (cores 0..31 send CB_XRES->bf16 to core 0 CB_XN; core 0 computes v_pred & x_t += delta*v_pred!) ----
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
            // Wait for all 32 tiles of x (bf16) to land in core 0's CB_XN!
            st.gath += A_D;
            wait_ge(S_GATH, st.gath);
            cb_point(CB_XN, XN_BASE, A_D, T16);
            cb_reserve_back(CB_XN, A_D);
            cb_push_back(CB_XN, A_D);
        } else if (lin < A_D) {
            push_opd(A_HEAD, 0, 0, 0, A);
        } else {
            push_opd(OP_NOP, 0, 0, 0, A);
        }
        sync_op(st);
    }  // end num_steps

    push_opd(OP_DONE, 0, 0, 0, A);
}
