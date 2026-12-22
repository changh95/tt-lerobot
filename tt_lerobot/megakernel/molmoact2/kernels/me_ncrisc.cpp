// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (MOLMO_EXPERT) NCRISC (NoC 0):
//   - Reads runtime (num_steps, dt_bits) from fixed-address 64-byte DRAM C_CTRL (zero trace recapture!)
//   - Phase 1: One-time 36L Context K/V projection (resident W_ctx_k/v) + in-place context_norm & k_norm
//   - Phase 2: Permanent L1 CB_XRES + Hub-multicast CB_ACT & CB_RSTD + direct 8-bank bfp8 reads
#include "api/dataflow/dataflow_api.h"
#include "me_defs.hpp"

using namespace molmo;
using namespace me;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
MO_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
MO_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t item, uint32_t item_bytes, uint32_t l1) {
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

struct Core {
    uint32_t x, y, lin, hubx, huby, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

MO_OS void load_core(Core& c) {
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.hubx = rta(R_HUBX);
    c.huby = rta(R_HUBY);
    c.gx0 = rta(R_GX0);
    c.gy0 = rta(R_GY0);
    c.gx1 = rta(R_GX1);
    c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < GRID_Y; ++i) {
        c.nocy[i] = rta(R_NOCY0 + i);
    }
}

constexpr uint32_t OP_WORDS = sizeof(Op) / 4;
constexpr uint32_t LAY_WORDS = sizeof(Lay) / 4;

FORCE_INLINE void share_oplay(const Op& o, const Lay& L, uint32_t k) {
    volatile tt_l1_ptr uint32_t* d = s_ptr(S_SHARE);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(&o);
    for (uint32_t i = 0; i < OP_WORDS; ++i) {
        d[i] = s[i];
    }
    s = reinterpret_cast<const uint32_t*>(&L);
    for (uint32_t i = 0; i < LAY_WORDS; ++i) {
        d[OP_WORDS + i] = s[i];
    }
    asm volatile("fence" ::: "memory");
    *s_ptr(S_OPK) = k + 1;
}

MO_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t step, uint32_t num_steps) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP, a0 = 0, a1 = 0;
    uint32_t in0_abs = A + L.in0;
    uint32_t q_abs = A + L.q;
    constexpr uint32_t TOTAL_RT = E_L * PT;

    switch (o.kind) {
        case K_PRECTX_MM:
            if (c.lin < PRECTX_RG * (E_D / 2)) {  // 96 cores
                const uint32_t rg = c.lin / (E_D / 2);
                kind = K_PRECTX_MM;
                a0 = (TOTAL_RT > rg) ? ((TOTAL_RT - rg + PRECTX_RG - 1) / PRECTX_RG) : 0;
            }
            break;
        case K_PRECTX_NORM:
            if (c.lin < TOTAL_RT) {
                kind = K_PRECTX_NORM;
                a0 = (TOTAL_RT - c.lin + NCORES - 1) / NCORES;
            }
            break;
        case K_IN:
            if (c.lin < E_D) {
                kind = K_IN;
                a1 = (step > 0) ? 1u : 0u;
            } else if (c.is_hub()) {
                kind = K_HUB_RSTD;
            }
            break;
        case K_ADANORM:
            if (c.lin < E_D) {
                kind = K_ADANORM;
            }
            break;
        case K_SELF_QKV:
            if (c.lin < 3 * E_HEADS) {  // 24 head cores: 0..7=Q, 8..15=K, 16..23=V
                kind = K_SELF_QKV;
                a0 = c.lin;
                in0_abs = cbase(CB_ACT);
            }
            break;
        case K_SELF_ATTN:
            if (c.lin < E_HEADS) {
                kind = K_SELF_ATTN;
                a0 = c.lin;
                q_abs = cbase(CB_ACT);
            }
            break;
        case K_O_RES:
            if (c.lin < E_D) {
                kind = K_O_RES;
                in0_abs = cbase(CB_ACT);
            } else if (c.is_hub()) {
                kind = K_HUB_RSTD;
            }
            break;
        case K_CROSS_Q:
            if (c.lin < E_HEADS) {
                kind = K_CROSS_Q;
                in0_abs = cbase(CB_ACT);
            }
            break;
        case K_CROSS_ATTN:
            if (c.lin < E_HEADS) {
                kind = K_CROSS_ATTN;
                q_abs = cbase(CB_ACT) + c.lin * E_HD * T16;
            }
            break;
        case K_GU:
            if (c.lin < E_I) {  // 96 cores
                kind = K_GU;
                in0_abs = cbase(CB_ACT);
            }
            break;
        case K_DOWN_RES:
            if (c.lin < DOWN_KG * E_D) {  // 72 cores
                kind = K_DOWN_RES;
                a0 = c.lin / E_D;
                in0_abs = cbase(CB_ACT) + a0 * DOWN_K * T16;
            } else if (c.is_hub()) {
                kind = K_HUB_RSTD;
            }
            break;
        case K_OUT:
            if (c.lin == 0) {
                kind = K_OUT;
                a1 = (step + 1 == num_steps) ? 1u : 0u;
                in0_abs = cbase(CB_ACT);
            }
            break;
        default: break;
    }
    d[OD_KIND] = kind;
    d[OD_LAYER] = o.layer;
    d[OD_STEP] = step;
    d[OD_ARG0] = a0;
    d[OD_ARG1] = a1;
    const uint32_t off[OA_N] = {L.in0,  L.w,  L.s16, L.s32, L.part, L.x32, L.stat, L.q,   L.kv,  L.msk,
                                L.head, L.ss, L.m,   L.pl,  L.op_,  L.pm,  L.d,    L.scr, L.o16, L.o32};
    for (uint32_t i = 0; i < OA_N; ++i) {
        d[OD_A + i] = A + off[i];
    }
    d[OD_A + OA_IN0] = in0_abs;
    d[OD_A + OA_Q] = q_abs;
    cb_push_back(CB_OPD, 1);
}

struct NState {
    uint32_t stat = 0;
    uint32_t down = 0;
};

MO_OS void exec_op(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t step, NState& st) {
    constexpr uint32_t TOTAL_RT = E_L * PT;
    switch (o.kind) {
        case K_PRECTX_MM:
            if (c.lin < PRECTX_RG * (E_D / 2)) {
                const uint32_t rg = c.lin / (E_D / 2);
                const uint32_t p = c.lin % (E_D / 2);
                cb_point(CB_W16, A + L.w, 128, T16);
                cb_point(CB_IN0, A + L.in0, 128, T16);
                // Load pair p of W_ctx_k (64 tiles) + W_ctx_v (64 tiles) ONCE into resident L1!
                cb_reserve_back(CB_W16, 128);
                const uint32_t aw = get_write_ptr(CB_W16);
                rd_bank(C_WCTX, OFF_CTX_K, p, 64 * T16, aw);
                rd_bank(C_WCTX, OFF_CTX_V, p, 64 * T16, aw + 64 * T16);
                noc_async_read_barrier();
                cb_push_back(CB_W16, 128);

                for (uint32_t rt = rg; rt < TOTAL_RT; rt += PRECTX_RG) {
                    const uint32_t l = rt / PT, r = rt % PT;
                    const uint32_t row_off = (l * MAX_PT + r) * V_NKV;
                    cb_reserve_back(CB_IN0, 64);
                    const uint32_t ai = get_write_ptr(CB_IN0);
                    for (uint32_t k = 0; k < V_NKV; ++k) {
                        rdp(C_K_ALL, T16, row_off + k, ai + k * T16);
                        rdp(C_V_ALL, T16, row_off + k, ai + (V_NKV + k) * T16);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_IN0, 64);
                }
            }
            break;

        case K_PRECTX_NORM:
            if (c.lin < TOTAL_RT) {
                cb_point(CB_IN0, A + L.in0, E_D, T16);
                for (uint32_t rt = c.lin; rt < TOTAL_RT; rt += NCORES) {
                    const uint32_t l = rt / PT, r = rt % PT;
                    const uint32_t row_off = (l * MAX_PT + r) * E_D;
                    // Push KC[l, r]
                    cb_reserve_back(CB_IN0, E_D);
                    uint32_t ai = get_write_ptr(CB_IN0);
                    for (uint32_t d = 0; d < E_D; ++d) {
                        rdp(C_KC, T16, row_off + d, ai + d * T16);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_IN0, E_D);
                    // Push VC[l, r]
                    cb_reserve_back(CB_IN0, E_D);
                    ai = get_write_ptr(CB_IN0);
                    for (uint32_t d = 0; d < E_D; ++d) {
                        rdp(C_VC, T16, row_off + d, ai + d * T16);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_IN0, E_D);
                }
            }
            break;

        case K_IN:
            if (c.lin < E_D) {
                const uint32_t n = c.lin;
                cb_point(CB_W16, A + L.w, 1, T16);
                cb_point(CB_S16, A + L.s16, 1, T16);
                cb_reserve_back(CB_W16, 1);
                cb_reserve_back(CB_S16, 1);
                rd_bank(C_WIN, 0, n, 1 * T16, get_write_ptr(CB_W16));
                rdp(C_BIN, T16, n, get_write_ptr(CB_S16));
                if (step == 0) {
                    cb_point(CB_X32, A + L.x32, 1, T32);
                    cb_reserve_back(CB_X32, 1);
                    rdp(C_NOISE, T32, 0, get_write_ptr(CB_X32));
                    noc_async_read_barrier();
                    cb_push_back(CB_X32, 1);
                } else {
                    cb_point(CB_IN0, A + L.in0, 1, T16);
                    cb_reserve_back(CB_IN0, 1);
                    rdp(C_XT16, T16, 0, get_write_ptr(CB_IN0));
                    noc_async_read_barrier();
                    cb_push_back(CB_IN0, 1);
                }
                cb_push_back(CB_W16, 1);
                cb_push_back(CB_S16, 1);
            } else if (c.is_hub()) {
                cb_point(CB_STAT, A + L.stat, E_D, T32);
                cb_reserve_back(CB_STAT, E_D);
                st.stat += E_D;
                wait_ge(S_STAT, st.stat);
                cb_push_back(CB_STAT, E_D);
            }
            break;

        case K_ADANORM:
            if (c.lin < E_D) {
                const uint32_t n = c.lin;
                const uint32_t vec_s1 = (o.sub_mode == 0)
                                            ? (9 * o.layer + 0)
                                            : (o.sub_mode == 1) ? (9 * o.layer + 3)
                                                                : (o.sub_mode == 2) ? (9 * o.layer + 6) : (E_L * 9);
                const uint32_t vec_sh = vec_s1 + 1;
                cb_reserve_back(CB_RSTD, 1);
                cb_push_back(CB_RSTD, 1);
                cb_point(CB_S16, A + L.s16, 2, T16);
                cb_reserve_back(CB_S16, 2);
                const uint32_t as = get_write_ptr(CB_S16);
                rdp(C_MOD_TAB, T16, (step * MOD_VECS_PER_STEP + vec_s1) * E_D + n, as);
                rdp(C_MOD_TAB, T16, (step * MOD_VECS_PER_STEP + vec_sh) * E_D + n, as + T16);
                noc_async_read_barrier();
                cb_push_back(CB_S16, 2);
            }
            break;

        case K_SELF_QKV:
            if (c.lin < 3 * E_HEADS) {
                const uint32_t h = c.lin;
                const bool is_qk = (h < 2 * E_HEADS);
                const uint32_t n16 = is_qk ? (E_HD + 15) : E_HD;
                cb_point(CB_IN0, cbase(CB_ACT), E_D, T16);
                cb_reserve_back(CB_IN0, E_D);
                cb_push_back(CB_IN0, E_D);
                cb_point(CB_W8, A + L.w, E_D * E_HD, T8);
                cb_point(CB_S16, A + L.s16, n16, T16);
                cb_reserve_back(CB_W8, E_D * E_HD);
                cb_reserve_back(CB_S16, n16);
                rd_bank(C_WE0 + o.layer, OFF_SQKV, h, E_D * E_HD * T8, get_write_ptr(CB_W8));
                const uint32_t as = get_write_ptr(CB_S16);
                const uint32_t b_base = o.layer * EV_N + EV_BSQKV + h * E_HD;
                for (uint32_t d = 0; d < E_HD; ++d) {
                    rdp(C_EVEC, T16, b_base + d, as + d * T16);
                }
                if (is_qk) {
                    for (uint32_t i = 0; i < 15; ++i) {
                        rdp(C_ROPE96, T16, i, as + (E_HD + i) * T16);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, E_D * E_HD);
                cb_push_back(CB_S16, n16);
            }
            break;

        case K_SELF_ATTN:
            if (c.lin < E_HEADS) {
                cb_point(CB_Q, cbase(CB_ACT), 3 * E_NATT, T16);
                cb_reserve_back(CB_Q, 3 * E_NATT);
                cb_push_back(CB_Q, 3 * E_NATT);
                cb_point(CB_MSK, A + L.msk, 1, T16);
                cb_reserve_back(CB_MSK, 1);
                rdp(C_SMASK, T16, 0, get_write_ptr(CB_MSK));
                noc_async_read_barrier();
                cb_push_back(CB_MSK, 1);
            }
            break;

        case K_O_RES:
            if (c.lin < E_D) {
                const uint32_t n = c.lin;
                const bool is_cross = (o.sub_mode != 0);
                const uint32_t w_off = is_cross ? OFF_CO : OFF_SO;
                const uint32_t b_off = o.layer * EV_N + (is_cross ? EV_BCO : EV_BSO) + n;
                const uint32_t g_vec = 9 * o.layer + (is_cross ? 5 : 2);
                cb_point(CB_IN0, cbase(CB_ACT), E_D, T16);
                cb_reserve_back(CB_IN0, E_D);
                cb_push_back(CB_IN0, E_D);
                cb_point(CB_W8, A + L.w, E_D, T8);
                cb_point(CB_S16, A + L.s16, 2, T16);
                cb_reserve_back(CB_W8, E_D);
                cb_reserve_back(CB_S16, 2);
                rd_bank(C_WE0 + o.layer, w_off, n, E_D * T8, get_write_ptr(CB_W8));
                const uint32_t as = get_write_ptr(CB_S16);
                rdp(C_EVEC, T16, b_off, as);
                rdp(C_MOD_TAB, T16, (step * MOD_VECS_PER_STEP + g_vec) * E_D + n, as + T16);
                noc_async_read_barrier();
                cb_push_back(CB_W8, E_D);
                cb_push_back(CB_S16, 2);
            } else if (c.is_hub()) {
                cb_point(CB_STAT, A + L.stat, E_D, T32);
                cb_reserve_back(CB_STAT, E_D);
                st.stat += E_D;
                wait_ge(S_STAT, st.stat);
                cb_push_back(CB_STAT, E_D);
            }
            break;

        case K_CROSS_Q:
            if (c.lin < E_HEADS) {
                const uint32_t h = c.lin;
                cb_point(CB_IN0, cbase(CB_ACT), E_D, T16);
                cb_reserve_back(CB_IN0, E_D);
                cb_push_back(CB_IN0, E_D);
                cb_point(CB_W8, A + L.w, E_D * E_HD, T8);
                cb_point(CB_S16, A + L.s16, E_HD, T16);
                cb_reserve_back(CB_W8, E_D * E_HD);
                cb_reserve_back(CB_S16, E_HD);
                rd_bank(C_WE0 + o.layer, OFF_CQ, h, E_D * E_HD * T8, get_write_ptr(CB_W8));
                const uint32_t as = get_write_ptr(CB_S16);
                const uint32_t b_base = o.layer * EV_N + EV_BCQ + h * E_HD;
                for (uint32_t d = 0; d < E_HD; ++d) {
                    rdp(C_EVEC, T16, b_base + d, as + d * T16);
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, E_D * E_HD);
                cb_push_back(CB_S16, E_HD);
            }
            break;

        case K_CROSS_ATTN:
            if (c.lin < E_HEADS) {
                const uint32_t h = c.lin;
                const uint32_t kv_layer_off = o.layer * MAX_PT * E_NATT;
                cb_point(CB_Q, cbase(CB_ACT) + h * E_HD * T16, E_HD, T16);
                cb_reserve_back(CB_Q, E_HD);
                cb_push_back(CB_Q, E_HD);
                cb_point(CB_KV, A + L.kv, 2 * PT * E_HD, T16);
                cb_point(CB_MSK, A + L.msk, PT, T16);
                cb_reserve_back(CB_KV, 2 * PT * E_HD);
                cb_reserve_back(CB_MSK, PT);
                const uint32_t akv = get_write_ptr(CB_KV), am = get_write_ptr(CB_MSK);
                for (uint32_t t = 0; t < PT; ++t) {
                    rdp(C_PMASK, T16, t, am + t * T16);
                    for (uint32_t d = 0; d < E_HD; ++d) {
                        rdp(C_KC, T16, kv_layer_off + t * E_NATT + h * E_HD + d, akv + (t * E_HD + d) * T16);
                        rdp(C_VC, T16, kv_layer_off + t * E_NATT + h * E_HD + d, akv + ((PT + t) * E_HD + d) * T16);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_KV, 2 * PT * E_HD);
                cb_push_back(CB_MSK, PT);
            }
            break;

        case K_GU:
            if (c.lin < E_I) {
                const uint32_t p = c.lin;
                cb_point(CB_IN0, cbase(CB_ACT), E_D, T16);
                cb_reserve_back(CB_IN0, E_D);
                cb_push_back(CB_IN0, E_D);
                cb_point(CB_W8, A + L.w, 2 * E_D, T8);
                cb_point(CB_S16, A + L.s16, 2, T16);
                cb_reserve_back(CB_W8, 2 * E_D);
                cb_reserve_back(CB_S16, 2);
                rd_bank(C_WE0 + o.layer, OFF_GU, p, 2 * E_D * T8, get_write_ptr(CB_W8));
                const uint32_t as = get_write_ptr(CB_S16);
                rdp(C_EVEC, T16, o.layer * EV_N + EV_BUP + p, as);
                rdp(C_EVEC, T16, o.layer * EV_N + EV_BGATE + p, as + T16);
                noc_async_read_barrier();
                cb_push_back(CB_W8, 2 * E_D);
                cb_push_back(CB_S16, 2);
            }
            break;

        case K_DOWN_RES:
            if (c.lin < DOWN_KG * E_D) {
                const uint32_t kg = c.lin / E_D, n = c.lin % E_D;
                cb_point(CB_IN0, cbase(CB_ACT) + kg * DOWN_K * T16, DOWN_K, T16);
                cb_reserve_back(CB_IN0, DOWN_K);
                cb_push_back(CB_IN0, DOWN_K);
                cb_point(CB_W8, A + L.w, DOWN_K, T8);
                cb_reserve_back(CB_W8, DOWN_K);
                rd_bank(C_WE0 + o.layer, OFF_DN, c.lin, DOWN_K * T8, get_write_ptr(CB_W8));
                if (kg == 0) {
                    cb_point(CB_S16, A + L.s16, 2, T16);
                    cb_reserve_back(CB_S16, 2);
                    const uint32_t as = get_write_ptr(CB_S16);
                    rdp(C_EVEC, T16, o.layer * EV_N + EV_BDOWN + n, as);
                    rdp(C_MOD_TAB, T16, (step * MOD_VECS_PER_STEP + 9 * o.layer + 8) * E_D + n, as + T16);
                }
                noc_async_read_barrier();
                cb_push_back(CB_W8, DOWN_K);
                if (kg == 0) {
                    cb_push_back(CB_S16, 2);
                    cb_point(CB_PART, A + L.part, DOWN_KG - 1, T32);
                    cb_reserve_back(CB_PART, DOWN_KG - 1);
                    st.down += DOWN_KG - 1;
                    wait_ge(S_DOWN, st.down);
                    cb_push_back(CB_PART, DOWN_KG - 1);
                }
            } else if (c.is_hub()) {
                cb_point(CB_STAT, A + L.stat, E_D, T32);
                cb_reserve_back(CB_STAT, E_D);
                st.stat += E_D;
                wait_ge(S_STAT, st.stat);
                cb_push_back(CB_STAT, E_D);
            }
            break;

        case K_OUT:
            if (c.lin == 0) {
                cb_point(CB_IN0, cbase(CB_ACT), E_D, T16);
                cb_reserve_back(CB_IN0, E_D);
                cb_push_back(CB_IN0, E_D);
                cb_point(CB_W16, A + L.w, E_D, T16);
                cb_point(CB_S16, A + L.s16, 2, T16);
                cb_point(CB_S32, A + L.s32, 1, T32);
                cb_reserve_back(CB_W16, E_D);
                cb_reserve_back(CB_S16, 2);
                cb_reserve_back(CB_S32, 1);
                rd_bank(C_WOUT, 0, 0, E_D * T16, get_write_ptr(CB_W16));
                const uint32_t as = get_write_ptr(CB_S16);
                rdp(C_BOUT, T16, 0, as);
                rdp(C_ACT_MASK, T16, 0, as + T16);
                rdp((step == 0) ? C_NOISE : C_XT, T32, 0, get_write_ptr(CB_S32));
                noc_async_read_barrier();
                cb_push_back(CB_W16, E_D);
                cb_push_back(CB_S16, 2);
                cb_push_back(CB_S32, 1);
            }
            break;

        default: break;
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    cb_reserve_back(CB_CONST, CST_N_BASE);
    for (uint32_t i = 0; i < CST_N_BASE; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }
    const uint32_t A = cbase(CB_ARENA);
    rdp(C_CTRL, 64, 0, A);
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(CB_CONST, CST_N_BASE);

    volatile tt_l1_ptr uint32_t* ctrl_in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A);
    const uint32_t num_steps = ctrl_in[0];
    const uint32_t dt_bits = ctrl_in[1];

    volatile tt_l1_ptr uint32_t* sc = s_ptr(S_CTRL);
    sc[0] = num_steps;
    sc[1] = dt_bits;
    asm volatile("fence" ::: "memory");
    *s_ptr(S_CTRL_RDY) = 1;

    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* hd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    hd[0] = num_steps;
    hd[1] = dt_bits;
    cb_push_back(CB_OPD, 1);

    NState st;
    uint32_t k = 0;

    for (uint32_t op = 0; op < N_OPS_ONCE; ++op, ++k) {
        const Op o = describe_once(op);
        const Lay L = layout(o);
        share_oplay(o, L, k);
        push_opd(o, L, c, A, 0, num_steps);
        exec_op(o, L, c, A, 0, st);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        *s_ptr(S_NCDONE) = k + 1;
        wait_ge(S_GO, k + 1);
    }

    for (uint32_t step = 0; step < num_steps; ++step) {
        for (uint32_t op = 0; op < N_OPS_STEP; ++op, ++k) {
            const Op o = describe_step(op);
            const Lay L = layout(o);
            share_oplay(o, L, k);
            push_opd(o, L, c, A, step, num_steps);
            exec_op(o, L, c, A, step, st);
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            *s_ptr(S_NCDONE) = k + 1;
            wait_ge(S_GO, k + 1);
        }
    }
    noc_async_full_barrier();
}
