// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EVO_EXPERT) NCRISC (NoC 0):
//   Zero full-grid multicast congestion: reads compact DRAM activation scratch (xn_e, ctx_e, h_e)
//   into local CB_INBUF IN PARALLEL with bfp8 weight bank reads in a single noc_async_read_barrier()!
#include "api/dataflow/dataflow_api.h"
#include "ee_defs.hpp"

using namespace evo;
using namespace ee;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
EVO_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
EVO_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t item, uint32_t item_bytes, uint32_t l1) {
    const uint32_t bank = item % N_BANKS;
    const uint32_t slot = item / N_BANKS;
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, cra(arena_arg) + reg_off + slot * item_bytes), l1, item_bytes);
}
EVO_NOINL void rd_tiles(uint32_t arg, uint32_t page0, uint32_t n_tiles, uint32_t l1) {
    const auto acc = dram(arg, T16);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        noc_async_read_page(page0 + i, acc, l1 + i * T16);
    }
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
FORCE_INLINE void inc_w(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, s_addr(w)), n);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}
FORCE_INLINE void wait_credits(uint32_t word0, uint32_t n, const uint32_t* base, uint32_t add) {
    for (uint32_t r = 0; r < n; ++r) {
        while (s_read(word0 + r) < base[r] + add) {
        }
    }
}
FORCE_INLINE void mcast_flag(
    uint32_t x0,
    uint32_t y0,
    uint32_t x1,
    uint32_t y1,
    uint32_t ndst,
    uint32_t src,
    uint32_t dst,
    uint32_t bytes,
    uint32_t src_w,
    uint32_t flg_w,
    uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(x0, y0, x1, y1, dst), bytes, ndst, true);
        noc_async_writes_flushed();
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, hubx, huby, colx, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
};

EVO_OS void load_core(Core& c) {
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX);
    c.wfy = rta(R_WFY);
    c.hubx = rta(R_HUBX);
    c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX);
    c.rowx0 = rta(R_ROWX0);
    c.rowx1 = rta(R_ROWX1);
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

struct NState {
    uint32_t wbase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t xattn = 0;
    uint32_t xattn_self = 0;
    uint32_t ff2 = 0;
    uint32_t pool = 0;
    uint32_t vrow = 0;
};

EVO_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t step, uint32_t num_steps) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP, a0 = 0, a1 = 0, a2 = 0;
    uint32_t in0_abs = A + L.in0;
    switch (o.kind) {
        case K_STATE1:
            if (c.lin < E_MLP) {
                kind = K_STATE1;
            }
            break;
        case K_STATE2:
            if (c.lin < E_D) {
                kind = K_STATE2;
                in0_abs = cbase(CB_INBUF);
            }
            break;
        case K_PREKV:
            if (c.y < PK_NB && split_n(E_NKV / 2, c.x) > 0) {
                kind = K_PREKV;
                a0 = split_n(E_NKV / 2, c.x);
                a1 = split_0(E_NKV / 2, c.x);
                a2 = L.w_slots;
            }
            break;
        case K_ACT1:
            if (c.lin < E_D) {
                kind = K_ACT1;
            }
            break;
        case K_ACT2:
            if (c.lin < E_D) {
                kind = K_ACT2;
                in0_abs = cbase(CB_INBUF);
            }
            break;
        case K_ACT3:
            if (c.lin < E_D) {
                kind = K_ACT3;
                in0_abs = cbase(CB_INBUF);
            }
            break;
        case K_LN:
            if (c.lin < RT) {
                kind = K_LN;
            }
            break;
        case K_Q:
            if (c.lin < E_NATT / 2) {
                kind = K_Q;
                in0_abs = cbase(CB_INBUF);
            }
            break;
        case K_XATTN:
            if (c.lin < RT * E_HEADS * XATTN_NP) {
                const uint32_t ch = c.lin % XATTN_NP;
                const uint32_t t0 = ch * 6;
                kind = K_XATTN;
                a0 = (PKT - t0 < 6) ? (PKT - t0) : 6;
                a1 = (ch == 0) ? 1u : 0u;
            }
            break;
        case K_O:
            if (c.lin < E_D) {
                kind = K_O;
                in0_abs = cbase(CB_INBUF);
            }
            break;
        case K_FF1:
            if (c.lin < E_FF / 2) {
                kind = K_FF1;
                in0_abs = cbase(CB_INBUF);
            }
            break;
        case K_FF2:
            if (c.lin < FF2_KG * (E_D / 2)) {
                kind = K_FF2;
                a0 = c.lin / (E_D / 2);
                in0_abs = cbase(CB_INBUF);
            }
            break;
        case K_POOL:
            if (c.lin < POOL_KG * (E_D / 2)) {
                kind = K_POOL;
                a0 = c.lin / (E_D / 2);
            }
            break;
        case K_MLP1:
            if (c.lin < E_MLP / 2) {
                kind = K_MLP1;
                in0_abs = cbase(CB_INBUF);
            }
            break;
        case K_MLP2:
            if (c.lin < HORIZON) {
                kind = K_MLP2;
                a0 = (c.lin < 2) ? 1u : 0u;
                a1 = (step + 1 == num_steps) ? 1u : 0u;
                in0_abs = cbase(CB_INBUF);
            }
            break;
        default: break;
    }
    d[OD_KIND] = kind;
    d[OD_LAYER] = o.layer;
    d[OD_STEP] = step;
    d[OD_ARG0] = a0;
    d[OD_ARG1] = a1;
    d[OD_ARG2] = a2;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.part, L.o16, L.o32, L.x32, L.scr, L.r,
                                L.q,   L.kv,  L.msk, L.ss,  L.m,    L.pl,  L.op_, L.pm,  L.d};
    for (uint32_t i = 0; i < OA_N; ++i) {
        d[OD_A + i] = A + off[i];
    }
    d[OD_A + OA_IN0] = in0_abs;
    cb_push_back(CB_OPD, 1);
}

EVO_OS void prekv_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = split_n(E_NKV / 2, c.x);
    if (np == 0) {
        return;
    }
    constexpr uint32_t nq = E_D / PREKV_PIECE;
    constexpr uint32_t pt = 2 * PREKV_PIECE;
    const uint32_t p0 = split_0(E_NKV / 2, c.x), wpages = np * nq, itiles = PK_RPB * PREKV_PIECE;
    cb_point(CB_W, A + L.w, L.w_slots * pt, T8);
    cb_point(CB_IN0, A + L.in0, nq * itiles, T16);
    cb_point(CB_S16, A + L.s16, 16, T16);
    const uint32_t fl = k << 16;
    uint32_t ip = 0, wc = 0, wp = 0, sp = 0;
    while (ip < nq || wp < wpages || sp < np) {
        if (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
            cb_push_back(CB_IN0, itiles);
            ++ip;
        }
        if (wc < wpages && cb_free(CB_W) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(CB_W, pt);
            ++wp;
        }
        if (sp < np && cb_free(CB_S16) >= 2) {
            const uint32_t p = p0 + sp;
            cb_reserve_back(CB_S16, 2);
            const uint32_t a16 = get_write_ptr(CB_S16);
            rdp(C_EVEC, T16, o.layer * EV_N + EV_BKV + 2 * p + 0, a16);
            rdp(C_EVEC, T16, o.layer * EV_N + EV_BKV + 2 * p + 1, a16 + T16);
            noc_async_read_barrier();
            cb_push_back(CB_S16, 2);
            ++sp;
        }
    }
}

EVO_OS void prekv_feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    constexpr uint32_t nq = E_D / PREKV_PIECE;
    constexpr uint32_t pb = 2 * PREKV_PIECE * T8;
    const uint32_t np = split_n(E_NKV / 2, c.x), pages = np * nq;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(C_WKV0 + o.layer), g0 = split_0(E_NKV / 2, c.x) * nq;
    const uint32_t s0 = A + L.stage, dst = A + L.w;
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[PK_NB - 1];
    auto issue = [&](uint32_t j) {
        const uint32_t g = g0 + j;
        noc_async_read_set_trid(1 + (j & 1));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(g % N_BANKS, warena + (g / N_BANKS) * pb), s0 + (j & 1) * pb, pb);
    };
    issue(0);
    if (pages > 1) {
        issue(1);
    }
    for (uint32_t j = 0; j < pages; ++j) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (j & 1))) {
        }
        invalidate_l1_cache();
        wait_credits(S_W_RDY0, PK_NB, st.wbase, j + 1);
        mcast_flag(
            c.colx, y0, c.colx, y1, PK_NB, s0 + (j & 1) * pb, dst + (j % L.w_slots) * pb, pb, S_SRC_W, S_W_VAL,
            (k << 16) + j + 1);
        if (j + 2 < pages) {
            issue(j + 2);
        }
    }
    noc_async_read_set_trid(0);
    for (uint32_t r = 0; r < PK_NB; ++r) {
        st.wbase[r] += pages;
    }
}

EVO_OS void exec_op(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t k, uint32_t step, NState& st) {
    const uint32_t inb = cbase(CB_INBUF);
    switch (o.kind) {
        case K_STATE1:
            if (c.lin < E_MLP) {
                cb_point(CB_IN0, A + L.in0, 1, T16);
                cb_point(CB_W, A + L.w, 1, T8);
                cb_point(CB_S16, A + L.s16, 1, T16);
                cb_reserve_back(CB_IN0, 1);
                cb_reserve_back(CB_W, 1);
                cb_reserve_back(CB_S16, 1);
                rdp(C_STATE_IN, T16, 0, get_write_ptr(CB_IN0));
                rd_bank(C_WST1, 0, c.lin, 1 * T8, get_write_ptr(CB_W));
                rdp(C_BST1, T16, c.lin, get_write_ptr(CB_S16));
                noc_async_read_barrier();
                cb_push_back(CB_IN0, 1);
                cb_push_back(CB_W, 1);
                cb_push_back(CB_S16, 1);
            }
            break;
        case K_STATE2:
            if (c.lin < E_D) {
                cb_point(CB_IN0, inb, E_MLP, T16);
                cb_point(CB_W, A + L.w, E_MLP, T8);
                cb_point(CB_S16, A + L.s16, 1, T16);
                cb_reserve_back(CB_IN0, E_MLP);
                cb_reserve_back(CB_W, E_MLP);
                cb_reserve_back(CB_S16, 1);
                rd_tiles(C_CTX_E, 0, E_MLP, get_write_ptr(CB_IN0));
                rd_bank(C_WST2, 0, c.lin, E_MLP * T8, get_write_ptr(CB_W));
                rdp(C_BST2, T16, c.lin, get_write_ptr(CB_S16));
                noc_async_read_barrier();
                cb_push_back(CB_IN0, E_MLP);
                cb_push_back(CB_W, E_MLP);
                cb_push_back(CB_S16, 1);
            }
            break;
        case K_PREKV:
            if (c.y < PK_NB) {
                prekv_receive(o, c, L, A, k);
            } else if (c.y == WF_Y) {
                prekv_feed_w(o, c, L, A, k, st);
            }
            break;
        case K_ACT1:
            if (c.lin < E_D) {
                const uint32_t n = c.lin;
                cb_point(CB_W, A + L.w, 1, T8);
                cb_point(CB_S16, A + L.s16, 1 + RT, T16);
                cb_reserve_back(CB_W, 1);
                cb_reserve_back(CB_S16, 1 + RT);
                rd_bank(C_WACT1, 0, n, 1 * T8, get_write_ptr(CB_W));
                const uint32_t as = get_write_ptr(CB_S16);
                rdp(C_BACT1, T16, n, as);
                for (uint32_t r = 0; r < RT; ++r) {
                    rdp(C_ACT_POS, T16, r * E_D + n, as + (1 + r) * T16);
                }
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
                cb_push_back(CB_W, 1);
                cb_push_back(CB_S16, 1 + RT);
            }
            break;
        case K_ACT2:
            if (c.lin < E_D) {
                cb_point(CB_IN0, inb, RT * E_D, T16);
                cb_point(CB_W, A + L.w, E_D, T8);
                cb_point(CB_S16, A + L.s16, 1, T16);
                cb_reserve_back(CB_IN0, RT * E_D);
                cb_reserve_back(CB_W, E_D);
                cb_reserve_back(CB_S16, 1);
                rd_tiles(C_XN_E, 0, RT * E_D, get_write_ptr(CB_IN0));
                rd_bank(C_WACT2, 0, c.lin, E_D * T8, get_write_ptr(CB_W));
                rdp(C_BACT2, T16, c.lin, get_write_ptr(CB_S16));
                noc_async_read_barrier();
                cb_push_back(CB_IN0, RT * E_D);
                cb_push_back(CB_W, E_D);
                cb_push_back(CB_S16, 1);
            }
            break;
        case K_ACT3:
            if (c.lin < E_D) {
                cb_point(CB_IN0, inb, RT * E_D, T16);
                cb_point(CB_W, A + L.w, E_D, T8);
                cb_point(CB_S16, A + L.s16, 1, T16);
                cb_reserve_back(CB_IN0, RT * E_D);
                cb_reserve_back(CB_W, E_D);
                cb_reserve_back(CB_S16, 1);
                rd_tiles(C_CTX_E, 0, RT * E_D, get_write_ptr(CB_IN0));
                rd_bank(C_WACT3, 0, c.lin, E_D * T8, get_write_ptr(CB_W));
                rdp(C_BACT3, T16, c.lin, get_write_ptr(CB_S16));
                noc_async_read_barrier();
                cb_push_back(CB_IN0, RT * E_D);
                cb_push_back(CB_W, E_D);
                cb_push_back(CB_S16, 1);
            }
            break;
        case K_LN:
            if (c.lin < RT) {
                const uint32_t r = c.lin;
                cb_point(CB_X32, A + L.x32, E_D, T32);
                cb_reserve_back(CB_X32, E_D);
                const uint32_t ax = get_write_ptr(CB_X32);
                for (uint32_t t = 0; t < E_D; ++t) {
                    rdp(C_X_E, T32, r * E_D + t, ax + t * T32);
                }
                noc_async_read_barrier();
                cb_push_back(CB_X32, E_D);
            }
            break;
        case K_Q:
            if (c.lin < E_NATT / 2) {
                const uint32_t p = c.lin;
                cb_point(CB_IN0, inb, RT * E_D, T16);
                cb_reserve_back(CB_IN0, RT * E_D);
                cb_push_back(CB_IN0, RT * E_D);  // already in CB_INBUF from 2-mcast K_LN!
                cb_point(CB_W, A + L.w, 2 * E_D, T8);
                cb_point(CB_S16, A + L.s16, 2, T16);
                cb_reserve_back(CB_W, 2 * E_D);
                cb_reserve_back(CB_S16, 2);
                rd_bank(C_WE0 + o.layer, OFF_Q, p, 2 * E_D * T8, get_write_ptr(CB_W));
                const uint32_t as = get_write_ptr(CB_S16);
                rdp(C_EVEC, T16, o.layer * EV_N + EV_BQ + 2 * p + 0, as);
                rdp(C_EVEC, T16, o.layer * EV_N + EV_BQ + 2 * p + 1, as + T16);
                noc_async_read_barrier();
                cb_push_back(CB_W, 2 * E_D);
                cb_push_back(CB_S16, 2);
            }
            break;
        case K_XATTN:
            if (c.lin < RT * E_HEADS * XATTN_NP) {
                const uint32_t qh = c.lin / XATTN_NP;
                const uint32_t ch = c.lin % XATTN_NP;
                const uint32_t r = qh / E_HEADS, h = qh % E_HEADS;
                const uint32_t t0 = ch * 6;
                const uint32_t n = (PKT - t0 < 6) ? (PKT - t0) : 6;
                cb_point(CB_Q, A + L.q, E_HD, T16);
                cb_point(CB_KV, A + L.kv, 2 * 6 * E_HD, T8);
                cb_point(CB_MSK, A + L.msk, 6, T16);
                cb_reserve_back(CB_Q, E_HD);
                cb_reserve_back(CB_KV, 2 * n * E_HD);
                cb_reserve_back(CB_MSK, n);
                const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(CB_KV), am = get_write_ptr(CB_MSK);
                for (uint32_t d = 0; d < E_HD; ++d) {
                    rdp(C_Q_E, T16, (h * RT + r) * E_HD + d, aq + d * T16);
                }
                for (uint32_t i = 0; i < n; ++i) {
                    rdp(C_CTX_MASK, T16, t0 + i, am + i * T16);
                    for (uint32_t d = 0; d < E_HD; ++d) {
                        rdp(C_KC0 + o.layer, T8, (t0 + i) * E_NATT + h * E_HD + d, akv + (i * E_HD + d) * T8);
                        rdp(C_VC0 + o.layer, T8, (t0 + i) * E_NATT + h * E_HD + d,
                            akv + ((n + i) * E_HD + d) * T8);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_Q, E_HD);
                cb_push_back(CB_KV, 2 * n * E_HD);
                cb_push_back(CB_MSK, n);

                if (ch == 0) {
                    cb_point(CB_IN0, A + L.in0, XATTN_NP * E_HD, T16);
                    cb_point(CB_S16, A + L.s16, XATTN_NP, T16);
                    cb_point(CB_PART, A + L.part, XATTN_NP, T32);
                    cb_reserve_back(CB_IN0, XATTN_NP * E_HD);
                    cb_reserve_back(CB_S16, XATTN_NP);
                    cb_reserve_back(CB_PART, XATTN_NP);
                    st.xattn_self += 1;
                    wait_ge(S_XATTN_SELF, st.xattn_self);
                    if constexpr (XATTN_NP > 1) {
                        st.xattn += XATTN_NP - 1;
                        wait_ge(S_XATTN, st.xattn);
                    }
                    cb_push_back(CB_IN0, XATTN_NP * E_HD);
                    cb_push_back(CB_S16, XATTN_NP);
                    cb_push_back(CB_PART, XATTN_NP);
                }
            }
            break;
        case K_O:
            if (c.lin < E_D) {
                const uint32_t n = c.lin;
                cb_point(CB_IN0, inb, RT * E_NATT, T16);
                cb_point(CB_W, A + L.w, E_NATT, T8);
                cb_point(CB_S16, A + L.s16, 1, T16);
                cb_point(CB_S32, A + L.s32, RT, T32);
                cb_reserve_back(CB_IN0, RT * E_NATT);
                cb_reserve_back(CB_W, E_NATT);
                cb_reserve_back(CB_S16, 1);
                cb_reserve_back(CB_S32, RT);
                rd_tiles(C_CTX_E, 0, RT * E_NATT, get_write_ptr(CB_IN0));
                rd_bank(C_WE0 + o.layer, OFF_O, n, E_NATT * T8, get_write_ptr(CB_W));
                rdp(C_EVEC, T16, o.layer * EV_N + EV_BO + n, get_write_ptr(CB_S16));
                const uint32_t ar = get_write_ptr(CB_S32);
                for (uint32_t r = 0; r < RT; ++r) {
                    rdp(C_X_E, T32, r * E_D + n, ar + r * T32);
                }
                noc_async_read_barrier();
                cb_push_back(CB_IN0, RT * E_NATT);
                cb_push_back(CB_W, E_NATT);
                cb_push_back(CB_S16, 1);
                cb_push_back(CB_S32, RT);
            }
            break;
        case K_FF1:
            if (c.lin < E_FF / 2) {
                const uint32_t p = c.lin;
                cb_point(CB_IN0, inb, RT * E_D, T16);
                cb_reserve_back(CB_IN0, RT * E_D);
                cb_push_back(CB_IN0, RT * E_D);  // already in CB_INBUF from 2-mcast K_LN!
                cb_point(CB_W, A + L.w, 2 * E_D, T8);
                cb_point(CB_S16, A + L.s16, 2, T16);
                cb_reserve_back(CB_W, 2 * E_D);
                cb_reserve_back(CB_S16, 2);
                rd_bank(C_WE0 + o.layer, OFF_FF1, p, 2 * E_D * T8, get_write_ptr(CB_W));
                const uint32_t as = get_write_ptr(CB_S16);
                const uint32_t b_off = (step * E_L + o.layer) * E_FF + 2 * p;
                rdp(C_BFF1_STEP, T16, b_off + 0, as);
                rdp(C_BFF1_STEP, T16, b_off + 1, as + T16);
                noc_async_read_barrier();
                cb_push_back(CB_W, 2 * E_D);
                cb_push_back(CB_S16, 2);
            }
            break;
        case K_FF2:
            if (c.lin < FF2_KG * (E_D / 2)) {
                const uint32_t kg = c.lin / (E_D / 2), p = c.lin % (E_D / 2);
                cb_point(CB_IN0, inb, RT * FF2_K, T16);
                cb_point(CB_W, A + L.w, 2 * FF2_K, T8);
                cb_reserve_back(CB_IN0, RT * FF2_K);
                cb_reserve_back(CB_W, 2 * FF2_K);
                rd_tiles(C_H_E, kg * RT * FF2_K, RT * FF2_K, get_write_ptr(CB_IN0));
                rd_bank(C_WE0 + o.layer, OFF_FF2, c.lin, 2 * FF2_K * T8, get_write_ptr(CB_W));
                if (kg == 0) {
                    cb_point(CB_S16, A + L.s16, 2, T16);
                    cb_point(CB_S32, A + L.s32, 2 * RT, T32);
                    cb_point(CB_PART, A + L.part, (FF2_KG - 1) * 2 * RT, T32);
                    cb_reserve_back(CB_S16, 2);
                    cb_reserve_back(CB_S32, 2 * RT);
                    const uint32_t as = get_write_ptr(CB_S16);
                    rdp(C_EVEC, T16, o.layer * EV_N + EV_BFF2 + 2 * p + 0, as);
                    rdp(C_EVEC, T16, o.layer * EV_N + EV_BFF2 + 2 * p + 1, as + T16);
                    const uint32_t ar = get_write_ptr(CB_S32);
                    for (uint32_t r = 0; r < RT; ++r) {
                        rdp(C_X_E, T32, r * E_D + 2 * p + 0, ar + (2 * r + 0) * T32);
                        rdp(C_X_E, T32, r * E_D + 2 * p + 1, ar + (2 * r + 1) * T32);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_IN0, RT * FF2_K);
                cb_push_back(CB_W, 2 * FF2_K);
                if (kg == 0) {
                    cb_push_back(CB_S16, 2);
                    cb_push_back(CB_S32, 2 * RT);
                    cb_reserve_back(CB_PART, (FF2_KG - 1) * 2 * RT);
                    st.ff2 += FF2_KG - 1;
                    wait_ge(S_FF2, st.ff2);
                    cb_push_back(CB_PART, (FF2_KG - 1) * 2 * RT);
                }
            }
            break;
        case K_POOL:
            if (c.lin < POOL_KG * (E_D / 2)) {
                const uint32_t kg = c.lin / (E_D / 2), p = c.lin % (E_D / 2);
                cb_point(CB_IN0, A + L.in0, 2 * POOL_CH, T16);
                cb_point(CB_W, A + L.w, 2 * 2 * POOL_CH, T8);
                // XN_E (all 56 tiles) is ALREADY in local CB_INBUF from 2-mcast K_LN -> zero DRAM read!
                if (kg == 0) {
                    cb_point(CB_S16, A + L.s16, 2, T16);
                    cb_point(CB_PART, A + L.part, (POOL_KG - 1) * 2, T32);
                    cb_reserve_back(CB_S16, 2);
                    const uint32_t as = get_write_ptr(CB_S16);
                    rdp(C_BPOOL, T16, 2 * p + 0, as);
                    rdp(C_BPOOL, T16, 2 * p + 1, as + T16);
                }
                uint32_t* z = reinterpret_cast<uint32_t*>(A + L.in0);
                for (uint32_t w = 0; w < 2 * POOL_CH * (T16 / 4); ++w) {
                    z[w] = 0;
                }
                if (kg == 0) {
                    noc_async_read_barrier();
                    cb_push_back(CB_S16, 2);
                }
                invalidate_l1_cache();
                for (uint32_t dh = 0; dh < POOL_ROWS; ++dh) {
                    const uint32_t h = kg * POOL_ROWS + dh;
                    const uint32_t rt = h >> 5, rr = h & 31u;
                    const uint32_t sb = (rr >> 4) * 256 + (rr & 15u) * 8;
                    for (uint32_t ch = 0; ch < 2; ++ch) {
                        const uint32_t item = (h * 2 + ch) * (E_D / 2) + p;
                        cb_reserve_back(CB_W, 2 * POOL_CH);
                        cb_reserve_back(CB_IN0, POOL_CH);
                        rd_bank(C_WPOOL, 0, item, 2 * POOL_CH * T8, get_write_ptr(CB_W));
                        const uint32_t dst_in0 = get_write_ptr(CB_IN0);
                        for (uint32_t kk = 0; kk < POOL_CH; ++kk) {
                            const uint32_t ct = ch * POOL_CH + kk;
                            const uint32_t* st_p = reinterpret_cast<const uint32_t*>(inb + (rt * E_D + ct) * T16);
                            uint32_t* dt_p = reinterpret_cast<uint32_t*>(dst_in0 + kk * T16);
                            for (uint32_t w = 0; w < 8; ++w) {
                                dt_p[w] = st_p[sb + w];
                                dt_p[128 + w] = st_p[sb + 128 + w];
                            }
                        }
                        asm volatile("fence" ::: "memory");
                        noc_async_read_barrier();
                        cb_push_back(CB_IN0, POOL_CH);
                        cb_push_back(CB_W, 2 * POOL_CH);
                    }
                }
                if (kg == 0) {
                    cb_reserve_back(CB_PART, (POOL_KG - 1) * 2);
                    st.pool += POOL_KG - 1;
                    wait_ge(S_POOL, st.pool);
                    cb_push_back(CB_PART, (POOL_KG - 1) * 2);
                }
            }
            break;
        case K_MLP1:
            if (c.lin < E_MLP / 2) {
                const uint32_t p = c.lin;
                cb_point(CB_IN0, inb, E_D, T16);
                cb_point(CB_W, A + L.w, 2 * E_D, T8);
                cb_point(CB_S16, A + L.s16, 2, T16);
                cb_reserve_back(CB_IN0, E_D);
                cb_reserve_back(CB_W, 2 * E_D);
                cb_reserve_back(CB_S16, 2);
                rd_tiles(C_CTX_E, 0, E_D, get_write_ptr(CB_IN0));
                rd_bank(C_WMLP1, 0, p, 2 * E_D * T8, get_write_ptr(CB_W));
                const uint32_t as = get_write_ptr(CB_S16);
                rdp(C_BMLP1, T16, 2 * p + 0, as);
                rdp(C_BMLP1, T16, 2 * p + 1, as + T16);
                noc_async_read_barrier();
                cb_push_back(CB_IN0, E_D);
                cb_push_back(CB_W, 2 * E_D);
                cb_push_back(CB_S16, 2);
            }
            break;
        case K_MLP2:
            if (c.lin < HORIZON) {
                const uint32_t h = c.lin;
                cb_point(CB_IN0, inb, E_MLP, T16);
                cb_point(CB_W, A + L.w, E_MLP, T8);
                cb_point(CB_S16, A + L.s16, 1, T16);
                cb_reserve_back(CB_IN0, E_MLP);
                cb_reserve_back(CB_W, E_MLP);
                cb_reserve_back(CB_S16, 1);
                rd_tiles(C_XN_E, 0, E_MLP, get_write_ptr(CB_IN0));
                rd_bank(C_WMLP2, 0, h, E_MLP * T8, get_write_ptr(CB_W));
                rdp(C_BMLP2, T16, h, get_write_ptr(CB_S16));
                noc_async_read_barrier();
                cb_push_back(CB_IN0, E_MLP);
                cb_push_back(CB_W, E_MLP);
                cb_push_back(CB_S16, 1);

                if (c.lin < 2) {
                    const uint32_t n_expect = (c.lin == 0) ? 32u : (HORIZON - 32u);
                    cb_point(CB_S32, A + L.s32, 1, T32);
                    cb_point(CB_PART, A + L.part, 1, T32);
                    cb_reserve_back(CB_S32, 1);
                    rdp((step == 0) ? C_NOISE : C_XT, T32, c.lin, get_write_ptr(CB_S32));
                    st.vrow += n_expect;
                    wait_ge(S_VROW, st.vrow);
                    noc_async_read_barrier();
                    invalidate_l1_cache();

                    cb_reserve_back(CB_PART, 1);
                    volatile tt_l1_ptr uint32_t* dst =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_PART));
                    for (uint32_t r = 0; r < 32; ++r) {
                        const uint32_t db = (r >> 4) * 512 + (r & 15u) * 16;
                        if (r < n_expect) {
                            volatile tt_l1_ptr uint32_t* src =
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + L.vraw + r * 128);
                            for (uint32_t w = 0; w < 16; ++w) {
                                dst[db + w] = src[w];
                                dst[db + 256 + w] = src[16 + w];
                            }
                        } else {
                            for (uint32_t w = 0; w < 16; ++w) {
                                dst[db + w] = 0;
                                dst[db + 256 + w] = 0;
                            }
                        }
                    }
                    asm volatile("fence" ::: "memory");
                    cb_push_back(CB_S32, 1);
                    cb_push_back(CB_PART, 1);
                }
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

    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }
    const uint32_t A = cbase(CB_ARENA);
    rdp(C_CTRL, 64, 0, A);
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(CB_CONST, CST_N);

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
        exec_op(o, L, c, A, k, 0, st);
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
            exec_op(o, L, c, A, k, step, st);
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            *s_ptr(S_NCDONE) = k + 1;
            wait_ge(S_GO, k + 1);
        }
    }
    noc_async_full_barrier();
}
