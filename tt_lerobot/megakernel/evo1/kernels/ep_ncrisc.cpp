// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (EVO_PREFIX) NCRISC (NoC 0) — Unfused W_PDOWN (bfp8 H_V) + 4-Feeder KV Multicast!
#include "api/dataflow/dataflow_api.h"
#include "ep_defs.hpp"

using namespace evo;
using namespace ep;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
EVO_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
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

FORCE_INLINE uint32_t side16_n(const Op& o, uint32_t p) {
    if (o.epi != E_BIAS_ROPE) {
        return 0;
    }
    return (p < P_HQ + P_HKV) ? (2 + 4 * o.rpb) : 2;
}
FORCE_INLINE uint32_t side32_n(const Op& o) { return (o.epi == E_RES) ? (mm_ct(o.what) * o.rpb) : 0; }

EVO_OS void read_side(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb;
    const uint32_t n16 = side16_n(o, p), n32 = side32_n(o);
    if (n16) {
        cb_reserve_back(CB_S16, n16);
        uint32_t a = get_write_ptr(CB_S16);
        rdp(C_BQKV, T16, o.layer * P_NQKV + 2 * p + 0, a + 0 * T16);
        rdp(C_BQKV, T16, o.layer * P_NQKV + 2 * p + 1, a + 1 * T16);
        a += 2 * T16;
        if (p < P_HQ + P_HKV) {
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t row = (r0 + r < PT) ? (r0 + r) : (PT - 1);
                rdp(C_COS, T16, row * 2 + 0, a + 0 * T16);
                rdp(C_SIN, T16, row * 2 + 0, a + 1 * T16);
                rdp(C_COS, T16, row * 2 + 1, a + 2 * T16);
                rdp(C_SIN, T16, row * 2 + 1, a + 3 * T16);
                a += 4 * T16;
            }
        }
    }
    if (n32) {
        cb_reserve_back(CB_S32, n32);
        uint32_t a = get_write_ptr(CB_S32);
        if (mm_is_col1(o.what)) {
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t row = (r0 + r < PT) ? (r0 + r) : (PT - 1);
                rdp(C_X_V, T16, row * P_D + p, a);
                a += T16;
            }
        } else {
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t row = (r0 + r < PT) ? (r0 + r) : (PT - 1);
                rdp(C_X_V, T16, row * P_D + 2 * p + 0, a);
                rdp(C_X_V, T16, row * P_D + 2 * p + 1, a + T16);
                a += 2 * T16;
            }
        }
    }
    noc_async_read_barrier();
    if (n16) {
        cb_push_back(CB_S16, n16);
    }
    if (n32) {
        cb_push_back(CB_S32, n32);
    }
}

EVO_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, r0 = c.y * rp, nq = mm_nq(o), p0 = mm_pair0(o, c.x);
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq, itiles = rp * o.piece;
    cb_point(CB_W, A + L.w, L.w_slots * pt, T8);
    cb_point(CB_IN08, A + L.in0, nq * itiles, T8);
    if (o.epi == E_BIAS_ROPE) {
        cb_point(CB_S16, A + L.s16, 2 * (2 + 4 * rp), T16);
    }
    if (o.epi == E_RES) {
        cb_point(CB_S32, A + L.s32, 4 * rp, T16);
    }
    const bool has_side = (o.epi == E_BIAS_ROPE || o.epi == E_RES);
    const uint32_t spairs = has_side ? np : 0;
    const uint32_t fl = k << 16;
    uint32_t ip = 0, wc = 0, wp = 0, sp = 0;
    while (ip < nq || wp < wpages || sp < spairs) {
        if (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
            cb_push_back(CB_IN08, itiles);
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
        if (sp < spairs) {
            const uint32_t n16 = side16_n(o, p0 + sp), n32 = side32_n(o);
            if ((n16 == 0 || cb_free(CB_S16) >= n16) && (n32 == 0 || cb_free(CB_S32) >= n32)) {
                read_side(o, p0 + sp, r0);
                ++sp;
            }
        }
    }
}

struct NState {
    uint32_t wbase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr = 0;
};

EVO_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(C_WP0 + o.layer);
    const uint32_t off = mm_arena_off(o), g0 = mm_pair0(o, c.x) * nq;
    const uint32_t s0 = A + L.stage, dst = A + L.w;
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[nr - 1];
    auto issue = [&](uint32_t j) {
        const uint32_t g = g0 + j;
        noc_async_read_set_trid(1 + (j & 1));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(g % N_BANKS, warena + off + (g / N_BANKS) * pb), s0 + (j & 1) * pb, pb);
    };
    issue(0);
    if (pages > 1) {
        issue(1);
    }
    for (uint32_t j = 0; j < pages; ++j) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (j & 1))) {
        }
        invalidate_l1_cache();
        wait_credits(S_W_RDY0, nr, st.wbase, j + 1);
        mcast_flag(
            c.colx, y0, c.colx, y1, nr, s0 + (j & 1) * pb, dst + (j % L.w_slots) * pb, pb, S_SRC_W, S_W_VAL,
            (k << 16) + j + 1);
        if (j + 2 < pages) {
            issue(j + 2);
        }
    }
    noc_async_read_set_trid(0);
    for (uint32_t r = 0; r < nr; ++r) {
        st.wbase[r] += pages;
    }
}

EVO_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    const bool is_final = (o.what == W_FINAL_RMS);
    cb_point(CB_X32, A + L.x32, 7, T16);
    cb_point(CB_R, A + L.r, NCG_P, T32);
    const uint32_t r = c.lin / NCG_P, c0 = (c.lin % NCG_P) * 7;
    cb_reserve_back(CB_X32, 7);
    const uint32_t ax = get_write_ptr(CB_X32);
    for (uint32_t t = 0; t < 7; ++t) {
        rdp(C_X_V, T16, r * P_D + c0 + t, ax + t * T16);
    }
    if (is_final) {
        cb_point(CB_S16, A + L.s16, 7, T16);
        cb_reserve_back(CB_S16, 7);
        const uint32_t aw = get_write_ptr(CB_S16);
        for (uint32_t t = 0; t < 7; ++t) {
            rdp(C_NORM_W, T16, c0 + t, aw + t * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_X32, 7);
    if (is_final) {
        cb_push_back(CB_S16, 7);
    }
    cb_reserve_back(CB_R, NCG_P);
    st.nr += NCG_P;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, NCG_P);
}

// 4-feeder KV multicast (eliminates 36-46x redundant DRAM reads of K_V and V_V!)
EVO_OS void feed_kv(const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t f = c.x - KVF_X0;
    const uint32_t half = PT * P_NKV;          // K pages (e.g. 18*4 = 72, 23*4 = 92)
    const uint32_t total = 2u * half;          // K + V pages (144..184)
    const uint32_t per = total / 4u;           // exact multiple of 4 since total = 8 * PT!
    const uint32_t p0 = f * per;
    const auto kc = dram(C_K_V, T16);
    const auto vc = dram(C_V_V, T16);
    const uint32_t base = A + L.kv;
    constexpr uint32_t CH = 16u;
    for (uint32_t q0 = 0; q0 < per; q0 += CH) {
        const uint32_t n = (per - q0 < CH) ? (per - q0) : CH;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t p = p0 + q0 + i;
            if (p < half) {
                noc_async_read_page(p, kc, base + p * T16);
            } else {
                noc_async_read_page(p - half, vc, base + p * T16);
            }
        }
        noc_async_read_barrier();
        noc_async_write_multicast(
            base + (p0 + q0) * T16,
            mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, base + (p0 + q0) * T16),
            n * T16,
            NCORES - 1u,
            false);
    }
    noc_async_write_barrier();
    mcast_flag(c.gx0, c.gy0, c.gx1, c.gy1, NCORES - 1u, 0, 0, 0, S_SRC_KV, S_KV_VAL0 + f, (k << 16) + 1u);
}

EVO_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t r = c.lin / 4;
    const uint32_t g = (c.lin / 2) & 1u;
    const uint32_t sub = c.lin & 1u;
    const uint32_t qh0 = g * P_GQA + sub * 4;
    const uint32_t nqh = (sub == 0) ? 4 : 3;
    const uint32_t nkt = r + 1;

    cb_point(CB_Q, A + L.q, nqh * P_HD, T16);
    cb_point(CB_KV, A + L.kv, 2 * PT * P_NKV, T16);
    cb_point(CB_MSK, A + L.msk, nkt, T16);
    cb_reserve_back(CB_Q, nqh * P_HD);
    cb_reserve_back(CB_MSK, nkt);
    const uint32_t aq = get_write_ptr(CB_Q), am = get_write_ptr(CB_MSK);
    for (uint32_t hh = 0; hh < nqh; ++hh) {
        const uint32_t h = qh0 + hh;
        for (uint32_t d = 0; d < P_HD; ++d) {
            rdp(C_Q_V, T16, (h * PT + r) * P_HD + d, aq + (hh * P_HD + d) * T16);
        }
    }
    for (uint32_t t = 0; t < nkt; ++t) {
        rdp(C_MASK, T16, r * PT + t, am + t * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_Q, nqh * P_HD);
    cb_push_back(CB_MSK, nkt);

    // Wait for all 4 KV feeders to finish multicasting K|V into A + L.kv!
    for (uint32_t f = 0; f < 4u; ++f) {
        wait_ge(S_KV_VAL0 + f, (k << 16) + 1u);
    }
    cb_reserve_back(CB_KV, 2 * PT * P_NKV);
    cb_push_back(CB_KV, 2 * PT * P_NKV);
}

EVO_OS void embed_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_S16, A + L.s16, 7, T16);
    const uint32_t ids = A + L.tok;
    const uint32_t vbuf = A + L.vbuf;
    const uint32_t rm = A + L.rm;
    const uint32_t rt = c.lin / NCG_P, grp = c.lin % NCG_P, c0 = grp * 7;

    rdp(C_SRC_IDX, 128, rt, ids);
    noc_async_read_barrier();
    invalidate_l1_cache();

    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids);
    uint32_t vt0 = 0xFFFFFFFFu, vt1 = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t t = tok[i];
        if (t & 0x80000000u) {
            const uint32_t vt = (t & 0x7FFFFFFFu) >> 5;
            if (vt0 == 0xFFFFFFFFu || vt0 == vt) {
                vt0 = vt;
            } else {
                vt1 = vt;
            }
        }
    }
    if (vt0 != 0xFFFFFFFFu) {
        for (uint32_t t = 0; t < 7; ++t) {
            rdp(C_VIS_OUT, T16, vt0 * P_D + c0 + t, vbuf + t * T16);
        }
    }
    if (vt1 != 0xFFFFFFFFu) {
        for (uint32_t t = 0; t < 7; ++t) {
            rdp(C_VIS_OUT, T16, vt1 * P_D + c0 + t, vbuf + (7 + t) * T16);
        }
    }
    const auto emb = dram(C_EMB, 896 * 2);
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t t = tok[i];
        if ((t & 0x80000000u) == 0) {
            noc_async_read(emb.get_noc_addr(t, grp * 448), rm + i * 448, 448);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t t = tok[i];
        if (t & 0x80000000u) {
            const uint32_t v = t & 0x7FFFFFFFu;
            const uint32_t vt = v >> 5;
            const uint32_t vr = v & 31u;
            const uint32_t slot = (vt == vt0) ? 0u : 1u;
            const uint32_t sb = (vr >> 4) * 256 + (vr & 15u) * 8;
            volatile tt_l1_ptr uint32_t* drow = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm + i * 448);
            for (uint32_t ct = 0; ct < 7; ++ct) {
                volatile tt_l1_ptr uint32_t* stile =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vbuf + (slot * 7 + ct) * T16);
                for (uint32_t w = 0; w < 8; ++w) {
                    drow[ct * 16 + w] = stile[sb + w];
                    drow[ct * 16 + 8 + w] = stile[sb + 128 + w];
                }
            }
        }
    }

    cb_reserve_back(CB_S16, 7);
    const uint32_t dst = get_write_ptr(CB_S16);
    for (uint32_t r = 0; r < 32; ++r) {
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm + r * 448);
        for (uint32_t ct = 0; ct < 7; ++ct) {
            for (uint32_t h = 0; h < 2; ++h) {
                volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    dst + ct * T16 + (((r >> 4) * 2 + h) * 256 + (r & 15u) * 16) * 2);
                const uint32_t s0 = ct * 16 + h * 8;
                for (uint32_t w = 0; w < 8; ++w) {
                    d[w] = src[s0 + w];
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(CB_S16, 7);
}

EVO_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP, a0 = 0, a1 = 0, a2 = 0;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_NORM && c.lin < o.items) {
        kind = K_NORM;
        a0 = (o.what == W_FINAL_RMS) ? 1u : 0u;
    } else if (o.kind == K_ATTN && c.lin < o.items) {
        kind = K_ATTN;
        a0 = (c.lin / 4) + 1;
        a1 = ((c.lin & 1u) == 0) ? 4 : 3;
        a2 = (c.lin / 2) & 1u;  // KV head g (0 or 1)
    } else if (o.kind == K_EMBED && c.lin < o.items) {
        kind = K_EMBED;
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
    d[OD_LAYER] = o.layer;
    d[OD_RPB] = o.rpb;
    d[OD_KT] = o.kt;
    d[OD_PIECE] = o.piece;
    if (o.kind == K_MM) {
        d[OD_NP] = mm_pairs(o, c.x);
        d[OD_P0] = mm_pair0(o, c.x);
    }
    d[OD_EPI] = o.epi;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_ARG0] = a0;
    d[OD_ARG1] = a1;
    d[OD_ARG2] = a2;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.o16, L.o32, L.x32, L.scr, L.r,
                                L.q,   L.kv,  L.msk, L.ss,  L.m,   L.pl,  L.op_, L.pm,  L.d};
    for (uint32_t i = 0; i < OA_N; ++i) {
        d[OD_A + i] = A + off[i];
    }
    cb_push_back(CB_OPD, 1);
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
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N);

    const uint32_t A = cbase(CB_ARENA);
    NState st;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        const Op o = describe(op);
        const Lay L = layout(o);
        share_oplay(o, L, op);
        push_opd(o, L, c, A);
        switch (o.kind) {
            case K_MM:
                if (c.y < o.nb) {
                    mm_receive(o, c, L, A, op);
                } else if (c.y == WF_Y) {
                    feed_w(o, c, L, A, op, st);
                }
                break;
            case K_NORM:
                if (c.lin < o.items) {
                    norm_read(o, c, L, A, st);
                }
                break;
            case K_ATTN:
                if (c.y == KVF_Y && c.x >= KVF_X0) {
                    feed_kv(c, L, A, op);
                } else if (c.lin < o.items) {
                    attn_read(o, c, L, A, op);
                }
                break;
            case K_EMBED:
                if (c.lin < o.items) {
                    embed_read(o, c, L, A);
                }
                break;
            default: break;
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        *s_ptr(S_NCDONE) = op + 1;
        wait_ge(S_GO, op + 1);
    }
    noc_async_full_barrier();
}
