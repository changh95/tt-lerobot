// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (DM05_EXPERT) NCRISC (NoC 0):
//   - Permanent L1 CB_XRES + Hub-multicast CB_ACT & CB_RSTD
//   - Direct bank-striped bfp8 weight reads across 8 Blackhole DRAM banks
//   - Double-buffered streaming KV chunk reads in K_ATTN (overlaps DRAM read with TRISC flash compute!)
#include "api/dataflow/dataflow_api.h"
#include "de_defs.hpp"

using namespace dm05;
using namespace de;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
DM_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
DM_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t item, uint32_t item_bytes, uint32_t l1) {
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

DM_OS void load_core(Core& c) {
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

DM_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t step, uint32_t num_steps) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP, a0 = 0, a1 = 0;
    uint32_t in0_abs = A + L.in0;
    switch (o.kind) {
        case K_IN:
            if (c.lin < E_D) {
                kind = K_IN;
                a1 = (step > 0) ? 1 : 0;  // pop previous step's CB_XRES
            } else if (c.is_hub()) {
                kind = K_HUB_RSTD;
            }
            break;
        case K_ADANORM:
            if (c.lin < E_D) {
                kind = K_ADANORM;
            }
            break;
        case K_QKV:
            if (c.lin < E_HQ + 2 * E_HKV) {  // 16 head cores
                kind = K_QKV;
                a0 = c.lin;
                in0_abs = cbase(CB_ACT);
            }
            break;
        case K_ATTN:
            if (c.lin < RT * E_HQ) {
                kind = K_ATTN;
                a0 = PT + RT;
            }
            break;
        case K_O:
            if (c.lin < E_D) {
                kind = K_O;
                in0_abs = cbase(CB_ACT);
            } else if (c.is_hub()) {
                kind = K_HUB_RSTD;
            }
            break;
        case K_RES_ADD:
            if (c.lin < E_D) {
                kind = K_RES_ADD;
            } else if (c.is_hub()) {
                kind = K_HUB_RSTD;
            }
            break;
        case K_GU:
            if (c.lin < E_I / 2) {  // 64 cores x 2 output tiles each = 128
                kind = K_GU;
                in0_abs = cbase(CB_ACT);
            }
            break;
        case K_DOWN:
            if (c.lin < DOWN_KG * E_D) {  // 64 cores (2 K-groups x 32 cols)
                kind = K_DOWN;
                a0 = c.lin / E_D;
                in0_abs = cbase(CB_ACT) + a0 * RT * DOWN_K * T16;
            } else if (c.is_hub()) {
                kind = K_HUB_RSTD;
            }
            break;
        case K_OUT:
            if (c.lin == 0) {
                kind = K_OUT;
                a1 = (step + 1 == num_steps) ? 1 : 0;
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
    cb_push_back(CB_OPD, 1);
}

struct NState {
    uint32_t stat = 0;
    uint32_t down = 0;
};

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
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N_BASE);

    const uint32_t num_steps = cra(C_NUM_STEPS);
    const uint32_t A = cbase(CB_ARENA);
    NState st;
    uint32_t k = 0;

    for (uint32_t step = 0; step < num_steps; ++step) {
        for (uint32_t op = 0; op < N_OPS_STEP; ++op, ++k) {
            const Op o = describe(op);
            const Lay L = layout(o);
            share_oplay(o, L, k);
            push_opd(o, L, c, A, step, num_steps);

            switch (o.kind) {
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
                            cb_point(CB_X32, A + L.x32, RT, T32);
                            cb_reserve_back(CB_X32, RT);
                            for (uint32_t r = 0; r < RT; ++r) {
                                rdp(C_NOISE, T32, r, get_write_ptr(CB_X32) + r * T32);
                            }
                            noc_async_read_barrier();
                            cb_push_back(CB_X32, RT);
                        } else {
                            cb_point(CB_IN0, A + L.in0, RT, T16);
                            cb_reserve_back(CB_IN0, RT);
                            for (uint32_t r = 0; r < RT; ++r) {
                                rdp(C_XT16, T16, r, get_write_ptr(CB_IN0) + r * T16);
                            }
                            noc_async_read_barrier();
                            cb_push_back(CB_IN0, RT);
                        }
                        cb_push_back(CB_W16, 1);
                        cb_push_back(CB_S16, 1);
                    } else if (c.is_hub()) {
                        cb_point(CB_STAT, A + L.stat, E_D * RT, T32);
                        cb_reserve_back(CB_STAT, E_D * RT);
                        st.stat += E_D;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, E_D * RT);
                    }
                    break;

                case K_ADANORM:
                    if (c.lin < E_D) {
                        const uint32_t n = c.lin;
                        const uint32_t vec_s1 =
                            (o.sub_mode == 0) ? (6 * o.layer + 0) : (o.sub_mode == 1) ? (6 * o.layer + 3) : (E_L * 6);
                        const uint32_t vec_sh = vec_s1 + 1;
                        cb_reserve_back(CB_RSTD, RT);
                        cb_push_back(CB_RSTD, RT);
                        cb_point(CB_S16, A + L.s16, 2, T16);
                        cb_reserve_back(CB_S16, 2);
                        const uint32_t as = get_write_ptr(CB_S16);
                        rdp(C_MOD_TAB, T16, (step * MOD_VECS_PER_STEP + vec_s1) * E_D + n, as);
                        rdp(C_MOD_TAB, T16, (step * MOD_VECS_PER_STEP + vec_sh) * E_D + n, as + T16);
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, 2);
                    }
                    break;

                case K_QKV:
                    if (c.lin < E_HQ + 2 * E_HKV) {
                        const uint32_t h = c.lin;
                        const bool is_qk = (h < E_HQ + E_HKV);
                        const bool is_q = (h < E_HQ);
                        cb_point(CB_IN0, cbase(CB_ACT), RT * E_D, T16);
                        cb_reserve_back(CB_IN0, RT * E_D);
                        cb_push_back(CB_IN0, RT * E_D);
                        cb_point(CB_W8, A + L.w, 4 * 2 * E_D, T8);
                        cb_reserve_back(CB_W8, 4 * 2 * E_D);
                        const uint32_t aw = get_write_ptr(CB_W8);
                        for (uint32_t p = 0; p < 4; ++p) {
                            rd_bank(C_WE0 + o.layer, OFF_QKV, 4 * h + p, 2 * E_D * T8, aw + p * 2 * E_D * T8);
                        }
                        if (is_qk) {
                            const uint32_t n16 = E_HD + 2 * RT * E_HD;
                            cb_point(CB_S16, A + L.s16, n16, T16);
                            cb_reserve_back(CB_S16, n16);
                            const uint32_t as = get_write_ptr(CB_S16);
                            const uint32_t w_off = o.layer * EV_N + (is_q ? 0 : E_HD);
                            const bool is_full = layer_is_full(o.layer);
                            const uint32_t cos_arg = is_full ? C_COS_FU : C_COS_SL;
                            const uint32_t sin_arg = is_full ? C_SIN_FU : C_SIN_SL;
                            for (uint32_t d = 0; d < E_HD; ++d) {
                                rdp(C_EVEC, T16, w_off + d, as + d * T16);
                            }
                            for (uint32_t r = 0; r < RT; ++r) {
                                for (uint32_t d = 0; d < E_HD; ++d) {
                                    rdp(cos_arg, T16, r * E_HD + d, as + (E_HD + r * E_HD + d) * T16);
                                    rdp(sin_arg, T16, r * E_HD + d, as + (E_HD + (RT + r) * E_HD + d) * T16);
                                }
                            }
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_W8, 4 * 2 * E_D);
                        if (is_qk) {
                            cb_push_back(CB_S16, E_HD + 2 * RT * E_HD);
                        }
                    }
                    break;

                case K_ATTN:
                    if (c.lin < RT * E_HQ) {
                        const uint32_t r = c.lin / E_HQ, h = c.lin % E_HQ, g = h / E_GQA;
                        constexpr uint32_t NKT = PT + RT;
                        const uint32_t kv_layer_off = o.layer * MAX_PT * E_NKV;

                        cb_point(CB_Q, A + L.q, E_HD, T16);
                        cb_point(CB_MSK, A + L.msk, NKT, T16);
                        cb_point(CB_KV, A + L.kv, 2 * KV_SLOT_T, T16);

                        cb_reserve_back(CB_Q, E_HD);
                        cb_reserve_back(CB_MSK, NKT);
                        const uint32_t aq = get_write_ptr(CB_Q), am = get_write_ptr(CB_MSK);
                        for (uint32_t d = 0; d < E_HD; ++d) {
                            rdp(C_Q_E, T16, (h * RT + r) * E_HD + d, aq + d * T16);
                        }
                        for (uint32_t t = 0; t < PT; ++t) {
                            rdp(C_PMASK, T16, t, am + t * T16);
                        }
                        for (uint32_t s = 0; s < RT; ++s) {
                            rdp(C_SMASK, T16, r * RT + s, am + (PT + s) * T16);
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_Q, E_HD);
                        cb_push_back(CB_MSK, NKT);

                        // Stream K|V chunks of KV_CHUNK (8) key tiles through double-buffered CB_KV!
                        for (uint32_t t0 = 0; t0 < NKT; t0 += KV_CHUNK) {
                            const uint32_t n = (NKT - t0 < KV_CHUNK) ? (NKT - t0) : KV_CHUNK;
                            cb_reserve_back(CB_KV, KV_SLOT_T);
                            const uint32_t akv = get_write_ptr(CB_KV);
                            for (uint32_t i = 0; i < n; ++i) {
                                const uint32_t kt = t0 + i;
                                if (kt < PT) {
                                    for (uint32_t d = 0; d < E_HD; ++d) {
                                        rdp(C_K_ALL, T16, kv_layer_off + kt * E_NKV + g * E_HD + d,
                                            akv + (i * E_HD + d) * T16);
                                        rdp(C_V_ALL, T16, kv_layer_off + kt * E_NKV + g * E_HD + d,
                                            akv + ((KV_CHUNK + i) * E_HD + d) * T16);
                                    }
                                } else {
                                    const uint32_t s = kt - PT;
                                    for (uint32_t d = 0; d < E_HD; ++d) {
                                        rdp(C_KS_E, T16, s * E_NKV + g * E_HD + d, akv + (i * E_HD + d) * T16);
                                        rdp(C_VS_E, T16, s * E_NKV + g * E_HD + d,
                                            akv + ((KV_CHUNK + i) * E_HD + d) * T16);
                                    }
                                }
                            }
                            noc_async_read_barrier();
                            cb_push_back(CB_KV, KV_SLOT_T);
                        }
                    }
                    break;

                case K_O:
                    if (c.lin < E_D) {
                        const uint32_t n = c.lin;
                        cb_point(CB_IN0, cbase(CB_ACT), RT * E_NQ, T16);
                        cb_reserve_back(CB_IN0, RT * E_NQ);
                        cb_push_back(CB_IN0, RT * E_NQ);
                        cb_point(CB_W8, A + L.w, E_NQ, T8);
                        cb_reserve_back(CB_W8, E_NQ);
                        rd_bank(C_WE0 + o.layer, OFF_O, n, E_NQ * T8, get_write_ptr(CB_W8));
                        noc_async_read_barrier();
                        cb_push_back(CB_W8, E_NQ);
                    } else if (c.is_hub()) {
                        cb_point(CB_STAT, A + L.stat, E_D * RT, T32);
                        cb_reserve_back(CB_STAT, E_D * RT);
                        st.stat += E_D;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, E_D * RT);
                    }
                    break;

                case K_RES_ADD:
                    if (c.lin < E_D) {
                        const uint32_t n = c.lin;
                        const uint32_t vec_gw = 6 * o.layer + ((o.sub_mode == 0) ? 2 : 5);
                        cb_reserve_back(CB_RSTD, RT);
                        cb_push_back(CB_RSTD, RT);
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_reserve_back(CB_S16, 1);
                        rdp(C_MOD_TAB, T16, (step * MOD_VECS_PER_STEP + vec_gw) * E_D + n, get_write_ptr(CB_S16));
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, 1);
                    } else if (c.is_hub()) {
                        cb_point(CB_STAT, A + L.stat, E_D * RT, T32);
                        cb_reserve_back(CB_STAT, E_D * RT);
                        st.stat += E_D;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, E_D * RT);
                    }
                    break;

                case K_GU:
                    if (c.lin < E_I / 2) {
                        const uint32_t base_p = 2 * c.lin;
                        cb_point(CB_IN0, cbase(CB_ACT), RT * E_D, T16);
                        cb_reserve_back(CB_IN0, RT * E_D);
                        cb_push_back(CB_IN0, RT * E_D);
                        cb_point(CB_W8, A + L.w, 2 * 2 * E_D, T8);
                        cb_reserve_back(CB_W8, 2 * 2 * E_D);
                        const uint32_t aw = get_write_ptr(CB_W8);
                        rd_bank(C_WE0 + o.layer, OFF_GU, base_p + 0, 2 * E_D * T8, aw);
                        rd_bank(C_WE0 + o.layer, OFF_GU, base_p + 1, 2 * E_D * T8, aw + 2 * E_D * T8);
                        noc_async_read_barrier();
                        cb_push_back(CB_W8, 2 * 2 * E_D);
                    }
                    break;

                case K_DOWN:
                    if (c.lin < DOWN_KG * E_D) {
                        const uint32_t kg = c.lin / E_D;
                        cb_point(CB_IN0, cbase(CB_ACT) + kg * RT * DOWN_K * T16, RT * DOWN_K, T16);
                        cb_reserve_back(CB_IN0, RT * DOWN_K);
                        cb_push_back(CB_IN0, RT * DOWN_K);
                        cb_point(CB_W8, A + L.w, DOWN_K, T8);
                        cb_reserve_back(CB_W8, DOWN_K);
                        rd_bank(C_WE0 + o.layer, OFF_DN, c.lin, DOWN_K * T8, get_write_ptr(CB_W8));
                        noc_async_read_barrier();
                        cb_push_back(CB_W8, DOWN_K);
                        if (kg == 0) {
                            cb_point(CB_PART, A + L.part, (DOWN_KG - 1) * RT, T32);
                            cb_reserve_back(CB_PART, (DOWN_KG - 1) * RT);
                            st.down += DOWN_KG - 1;
                            wait_ge(S_DOWN, st.down);
                            cb_push_back(CB_PART, (DOWN_KG - 1) * RT);
                        }
                    } else if (c.is_hub()) {
                        cb_point(CB_STAT, A + L.stat, E_D * RT, T32);
                        cb_reserve_back(CB_STAT, E_D * RT);
                        st.stat += E_D;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, E_D * RT);
                    }
                    break;

                case K_OUT:
                    if (c.lin == 0) {
                        cb_point(CB_IN0, cbase(CB_ACT), RT * E_D, T16);
                        cb_reserve_back(CB_IN0, RT * E_D);
                        cb_push_back(CB_IN0, RT * E_D);
                        cb_point(CB_W16, A + L.w, E_D, T16);
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_point(CB_S32, A + L.s32, RT, T32);
                        cb_reserve_back(CB_W16, E_D);
                        cb_reserve_back(CB_S16, 1);
                        cb_reserve_back(CB_S32, RT);
                        rd_bank(C_WOUT, 0, 0, E_D * T16, get_write_ptr(CB_W16));
                        rdp(C_BOUT, T16, 0, get_write_ptr(CB_S16));
                        const uint32_t xt_arg = (step == 0) ? C_NOISE : C_XT;
                        const uint32_t axt = get_write_ptr(CB_S32);
                        for (uint32_t r = 0; r < RT; ++r) {
                            rdp(xt_arg, T32, r, axt + r * T32);
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_W16, E_D);
                        cb_push_back(CB_S16, 1);
                        cb_push_back(CB_S32, RT);
                    }
                    break;
                default: break;
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            *s_ptr(S_NCDONE) = k + 1;
            wait_ge(S_GO, k + 1);
        }
    }
    noc_async_full_barrier();
}
