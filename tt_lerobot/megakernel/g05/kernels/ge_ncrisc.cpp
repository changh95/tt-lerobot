// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (G05_EXPERT) NCRISC (NoC 0):
//   - Permanent-L1 residual + AdaRMS scale/shift/gate readers
//   - Direct 8-bank bfp8 weight reads (no intermediate feeder row needed at RT=1!)
//   - Hub waits for 32 x^2 arrivals during K_IN / K_O / K_DOWN and pushes CB_STAT -> Hub TRISC
#include "api/dataflow/dataflow_api.h"
#include "ge_defs.hpp"

using namespace g05;
using namespace ge;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
G05_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
G05_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t item, uint32_t item_bytes, uint32_t l1) {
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

G05_OS void load_core(Core& c) {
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

G05_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t step) {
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
            } else if (c.is_hub()) {
                kind = K_HUB_RSTD;
            }
            break;
        case K_ADANORM:
            if (c.lin < E_D) {
                kind = K_ADANORM;
                a0 = (o.sub == 2) ? 1u : 0u;  // 1 = final norm -> pop CB_XRES!
            }
            break;
        case K_QKV:
            if (c.lin < E_QKV_PAIRS) {
                kind = K_QKV;
                in0_abs = cbase(CB_XN);
            }
            break;
        case K_QKNORM:
            if (c.lin < E_HQ + E_HKV) {
                kind = K_QKNORM;
            }
            break;
        case K_ATTN:
            if (c.lin < E_HQ) {
                kind = K_ATTN;
                a0 = o.is_cross ? (PT + 1) : 1;
                a1 = o.is_cross;
            }
            break;
        case K_O:
            if (c.lin < E_D) {
                kind = K_O;
                in0_abs = cbase(CB_CTX);
            } else if (c.is_hub()) {
                kind = K_HUB_RSTD;
            }
            break;
        case K_GU:
            if (c.lin < E_GU_CORES) {
                kind = K_GU;
                in0_abs = cbase(CB_XN);
            }
            break;
        case K_DOWN:
            if (c.lin < DOWN_KG * E_D) {
                kind = K_DOWN;
                a0 = c.lin / E_D;
                in0_abs = cbase(CB_HDOWN) + a0 * DOWN_K * T16;
            } else if (c.is_hub()) {
                kind = K_HUB_RSTD;
            }
            break;
        case K_OUT:
            if (c.lin == 0) {
                kind = K_OUT;
                in0_abs = cbase(CB_XN);
            }
            break;
        default: break;
    }
    d[OD_KIND] = kind;
    d[OD_LAYER] = o.layer;
    d[OD_STEP] = step;
    d[OD_ARG0] = a0;
    d[OD_ARG1] = a1;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.part, L.o16, L.o32, L.x32, L.q, L.kv,
                                L.msk, L.ss,  L.m,   L.pl,  L.op_,  L.pm,  L.d,   L.ir,  L.scr};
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
    cb_reserve_back(CB_CONST, CST_BASIC_N);
    for (uint32_t i = 0; i < CST_BASIC_N; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_BASIC_N);

    const uint32_t num_steps = cra(C_NUM_STEPS);
    const uint32_t A = cbase(CB_ARENA);
    NState st;
    uint32_t k = 0;

    for (uint32_t step = 0; step < num_steps; ++step) {
        const uint32_t ada_step_base = step * E_ADA_VECS;
        for (uint32_t op = 0; op < N_OPS_STEP; ++op, ++k) {
            const Op o = describe(op);
            const Lay L = layout(o);
            share_oplay(o, L, k);
            push_opd(o, L, c, A, step);

            switch (o.kind) {
                case K_IN:
                    if (c.lin < E_D) {
                        const uint32_t n = c.lin;
                        cb_point(CB_X32, A + L.x32, 1, T32);
                        cb_point(CB_W16, A + L.w, 1, T16);
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_reserve_back(CB_X32, 1);
                        cb_reserve_back(CB_W16, 1);
                        cb_reserve_back(CB_S16, 1);
                        rdp((step == 0) ? C_NOISE : C_XT, T32, 0, get_write_ptr(CB_X32));
                        rd_bank(C_WIN, 0, n, 1 * T16, get_write_ptr(CB_W16));
                        rdp(C_BIN, T16, n, get_write_ptr(CB_S16));
                        noc_async_read_barrier();
                        cb_push_back(CB_X32, 1);
                        cb_push_back(CB_W16, 1);
                        cb_push_back(CB_S16, 1);
                    } else if (c.is_hub()) {
                        cb_reserve_back(CB_STAT, E_D);
                        st.stat += E_D;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, E_D);
                    }
                    break;
                case K_ADANORM:
                    if (c.lin < E_D) {
                        const uint32_t n = c.lin;
                        cb_reserve_back(CB_RSTD, 1);
                        cb_push_back(CB_RSTD, 1);
                        cb_point(CB_S16, A + L.s16, 2, T16);
                        cb_reserve_back(CB_S16, 2);
                        const uint32_t v_base = (o.sub == 2) ? 144 : (6 * o.layer + ((o.sub == 0) ? 0 : 3));
                        const uint32_t as = get_write_ptr(CB_S16);
                        rdp(C_ADA, T16, (ada_step_base + v_base + 0) * E_D + n, as);
                        rdp(C_ADA, T16, (ada_step_base + v_base + 1) * E_D + n, as + T16);
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, 2);
                    }
                    break;
                case K_QKV:
                    if (c.lin < E_QKV_PAIRS) {
                        cb_point(CB_IN0, cbase(CB_XN), E_D, T16);
                        cb_reserve_back(CB_IN0, E_D);
                        cb_push_back(CB_IN0, E_D);
                        cb_point(CB_W8, A + L.w, 64, T8);
                        cb_reserve_back(CB_W8, 64);
                        rd_bank(C_WE0 + o.layer, OFF_QKV, c.lin, 64 * T8, get_write_ptr(CB_W8));
                        noc_async_read_barrier();
                        cb_push_back(CB_W8, 64);
                    }
                    break;
                case K_QKNORM:
                    if (c.lin < E_HQ + E_HKV) {
                        const bool is_k = (c.lin >= E_HQ);
                        const uint32_t h = is_k ? (c.lin - E_HQ) : c.lin;
                        cb_point(CB_Q, A + L.q, E_HD, T16);
                        cb_point(CB_S16, A + L.s16, E_HD + 4, T16);
                        cb_reserve_back(CB_Q, E_HD);
                        cb_reserve_back(CB_S16, E_HD + 4);
                        const uint32_t aq = get_write_ptr(CB_Q), as = get_write_ptr(CB_S16);
                        const uint32_t src_arg = is_k ? C_KS_E : C_Q_E;
                        for (uint32_t d = 0; d < E_HD; ++d) {
                            rdp(src_arg, T16, h * E_HD + d, aq + d * T16);
                            rdp(C_QKNORM, T16, o.layer * 16 + (is_k ? 8 : 0) + d, as + d * T16);
                        }
                        rdp(C_COS, T16, 0, as + (E_HD + 0) * T16);
                        rdp(C_SIN, T16, 0, as + (E_HD + 1) * T16);
                        rdp(C_COS, T16, 1, as + (E_HD + 2) * T16);
                        rdp(C_SIN, T16, 1, as + (E_HD + 3) * T16);
                        noc_async_read_barrier();
                        cb_push_back(CB_Q, E_HD);
                        cb_push_back(CB_S16, E_HD + 4);
                    }
                    break;
                case K_ATTN:
                    if (c.lin < E_HQ) {
                        const uint32_t h = c.lin, g = h / E_GQA;
                        const uint32_t nkt = o.is_cross ? (PT + 1) : 1;
                        cb_point(CB_Q, A + L.q, 2 * E_HD, T16);
                        cb_point(CB_KV, A + L.kv, 2 * nkt * E_HD, T16);
                        cb_reserve_back(CB_Q, 2 * E_HD);
                        cb_reserve_back(CB_KV, 2 * nkt * E_HD);
                        const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(CB_KV);
                        for (uint32_t d = 0; d < E_HD; ++d) {
                            rdp(C_Q_E, T16, h * E_HD + d, aq + d * T16);
                            rdp(C_G_E, T16, h * E_HD + d, aq + (E_HD + d) * T16);
                        }
                        if (o.is_cross) {
                            const uint32_t fidx = full_idx(o.layer);
                            cb_point(CB_MSK, A + L.msk, nkt, T16);
                            cb_reserve_back(CB_MSK, nkt);
                            const uint32_t am = get_write_ptr(CB_MSK);
                            for (uint32_t t = 0; t < PT; ++t) {
                                rdp(C_PMASK, T16, t, am + t * T16);
                                for (uint32_t d = 0; d < E_HD; ++d) {
                                    rdp(C_KC0 + fidx, T16, t * E_NKV + g * E_HD + d, akv + (t * E_HD + d) * T16);
                                    rdp(C_VC0 + fidx, T16, t * E_NKV + g * E_HD + d, akv + ((nkt + t) * E_HD + d) * T16);
                                }
                            }
                            rdp(C_CONST, T16, CST_ZERO, am + PT * T16);  // bidirectional action self-attn mask = 0.0
                            for (uint32_t d = 0; d < E_HD; ++d) {
                                rdp(C_KS_E, T16, g * E_HD + d, akv + (PT * E_HD + d) * T16);
                                rdp(C_VS_E, T16, g * E_HD + d, akv + ((nkt + PT) * E_HD + d) * T16);
                            }
                            noc_async_read_barrier();
                            cb_push_back(CB_MSK, nkt);
                        } else {
                            for (uint32_t d = 0; d < E_HD; ++d) {
                                rdp(C_KS_E, T16, g * E_HD + d, akv + d * T16);
                                rdp(C_VS_E, T16, g * E_HD + d, akv + (E_HD + d) * T16);
                            }
                            noc_async_read_barrier();
                        }
                        cb_push_back(CB_Q, 2 * E_HD);
                        cb_push_back(CB_KV, 2 * nkt * E_HD);
                    }
                    break;
                case K_O:
                    if (c.lin < E_D) {
                        const uint32_t n = c.lin;
                        cb_point(CB_IN0, cbase(CB_CTX), E_NQ, T16);
                        cb_reserve_back(CB_IN0, E_NQ);
                        cb_push_back(CB_IN0, E_NQ);
                        cb_point(CB_W8, A + L.w, E_NQ, T8);
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_reserve_back(CB_W8, E_NQ);
                        cb_reserve_back(CB_S16, 1);
                        rd_bank(C_WE0 + o.layer, OFF_O, n, E_NQ * T8, get_write_ptr(CB_W8));
                        rdp(C_ADA, T16, (ada_step_base + 6 * o.layer + 2) * E_D + n, get_write_ptr(CB_S16));
                        noc_async_read_barrier();
                        cb_push_back(CB_W8, E_NQ);
                        cb_push_back(CB_S16, 1);
                    } else if (c.is_hub()) {
                        cb_reserve_back(CB_STAT, E_D);
                        st.stat += E_D;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, E_D);
                    }
                    break;
                case K_GU:
                    if (c.lin < E_GU_CORES) {
                        cb_point(CB_IN0, cbase(CB_XN), E_D, T16);
                        cb_reserve_back(CB_IN0, E_D);
                        cb_push_back(CB_IN0, E_D);
                        cb_point(CB_W8, A + L.w, 128, T8);
                        cb_reserve_back(CB_W8, 128);
                        const uint32_t aw = get_write_ptr(CB_W8);
                        rd_bank(C_WE0 + o.layer, OFF_GU, 2 * c.lin + 0, 64 * T8, aw);
                        rd_bank(C_WE0 + o.layer, OFF_GU, 2 * c.lin + 1, 64 * T8, aw + 64 * T8);
                        noc_async_read_barrier();
                        cb_push_back(CB_W8, 128);
                    }
                    break;
                case K_DOWN:
                    if (c.lin < DOWN_KG * E_D) {
                        const uint32_t kg = c.lin / E_D, n = c.lin % E_D;
                        cb_point(CB_IN0, cbase(CB_HDOWN) + kg * DOWN_K * T16, DOWN_K, T16);
                        cb_reserve_back(CB_IN0, DOWN_K);
                        cb_push_back(CB_IN0, DOWN_K);
                        cb_point(CB_W8, A + L.w, DOWN_K, T8);
                        cb_reserve_back(CB_W8, DOWN_K);
                        rd_bank(C_WE0 + o.layer, OFF_DN, c.lin, DOWN_K * T8, get_write_ptr(CB_W8));
                        if (kg == 0) {
                            cb_point(CB_S16, A + L.s16, 1, T16);
                            cb_reserve_back(CB_S16, 1);
                            rdp(C_ADA, T16, (ada_step_base + 6 * o.layer + 5) * E_D + n, get_write_ptr(CB_S16));
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_W8, DOWN_K);
                        if (kg == 0) {
                            cb_push_back(CB_S16, 1);
                            cb_point(CB_PART, A + L.part, 1, T32);
                            cb_reserve_back(CB_PART, 1);
                            st.down += 1;
                            wait_ge(S_DOWN, st.down);
                            cb_push_back(CB_PART, 1);
                        }
                    } else if (c.is_hub()) {
                        cb_reserve_back(CB_STAT, E_D);
                        st.stat += E_D;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, E_D);
                    }
                    break;
                case K_OUT:
                    if (c.lin == 0) {
                        cb_point(CB_IN0, cbase(CB_XN), E_D, T16);
                        cb_reserve_back(CB_IN0, E_D);
                        cb_push_back(CB_IN0, E_D);
                        cb_point(CB_W16, A + L.w, E_D, T16);
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_point(CB_S32, A + L.s32, 2, T32);
                        cb_reserve_back(CB_W16, E_D);
                        cb_reserve_back(CB_S16, 1);
                        cb_reserve_back(CB_S32, 2);
                        rd_bank(C_WOUT, 0, 0, E_D * T16, get_write_ptr(CB_W16));
                        rdp(C_BOUT, T16, 0, get_write_ptr(CB_S16));
                        const uint32_t as32 = get_write_ptr(CB_S32);
                        rdp((step == 0) ? C_NOISE : C_XT, T32, 0, as32);
                        rdp(C_DIMMASK, T32, 0, as32 + T32);
                        noc_async_read_barrier();
                        cb_push_back(CB_W16, E_D);
                        cb_push_back(CB_S16, 1);
                        cb_push_back(CB_S32, 2);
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
