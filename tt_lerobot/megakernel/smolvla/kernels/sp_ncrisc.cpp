// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (SMOL_PREFIX) NCRISC (NoC 0):
//   - Language embedding lookup + tilize
//   - Depth-4 trid bank-striped bfp8 weight feeders + compute core receivers + RoPE / fp32 residual side reads
//   - RMSNorm reads
//   - Attention with 1D row KV multicast across query rows (5x..8x less DRAM KV traffic!)
#include "api/dataflow/dataflow_api.h"
#include "sp_defs.hpp"

using namespace smol;
using namespace sp;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
SMOL_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

SMOL_OS void load_core(Core& c) {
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
    return (o.epi == E_ROPE && p < 20) ? (4 * o.rpb) : 0;
}
FORCE_INLINE uint32_t side32_n(const Op& o) {
    return (o.epi == E_RES || o.epi == E_RES_LAST) ? (o.ct * o.rpb) : 0;
}

SMOL_OS void read_side(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb, ct = o.ct;
    const uint32_t n16 = side16_n(o, p), n32 = side32_n(o);
    if (n16) {
        cb_reserve_back(CB_S16, n16);
        uint32_t a = get_write_ptr(CB_S16);
        for (uint32_t r = 0; r < rp; ++r) {
            const uint32_t row = (r0 + r < PT) ? (r0 + r) : (PT - 1);
            rdp(C_COS, T16, row * 2 + 0, a + 0 * T16);
            rdp(C_SIN, T16, row * 2 + 0, a + 1 * T16);
            rdp(C_COS, T16, row * 2 + 1, a + 2 * T16);
            rdp(C_SIN, T16, row * 2 + 1, a + 3 * T16);
            a += 4 * T16;
        }
    }
    if (n32) {
        cb_reserve_back(CB_S32, n32);
        uint32_t a = get_write_ptr(CB_S32);
        const uint32_t row_base = (o.epi == E_RES_LAST) ? (PT - 1) : r0;
        for (uint32_t r = 0; r < rp; ++r) {
            for (uint32_t t = 0; t < ct; ++t) {
                rdp(C_X_V, T32, (row_base + r) * V_D + ct * p + t, a);
                a += T32;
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

SMOL_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, ct = o.ct, r0 = c.y * rp, nq = mm_nq(o), p0 = mm_pair0(o, c.x);
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq, itiles = rp * o.piece;
    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    cb_point(icb, A + L.in0, nq * itiles, o.in0_8 ? T8 : T16);
    if (o.epi == E_ROPE) {
        cb_point(CB_S16, A + L.s16, 8 * rp, T16);
    }
    if (o.epi == E_RES || o.epi == E_RES_LAST) {
        cb_point(CB_S32, A + L.s32, 2 * ct * rp, T32);
    }
    const bool has_side = (o.epi == E_ROPE || o.epi == E_RES || o.epi == E_RES_LAST);
    const uint32_t spairs = has_side ? np : 0;
    const uint32_t fl = k << 16;
    uint32_t ip = 0, wc = 0, wp = 0, sp = 0;
    while (ip < nq || wp < wpages || sp < spairs) {
        if (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
            cb_push_back(icb, itiles);
            ++ip;
        }
        if (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(wcb, pt);
            ++wp;
        }
        if (sp < spairs) {
            const uint32_t n16 = side16_n(o, p0 + sp), n32 = side32_n(o);
            if ((n16 == 0 || cb_free(CB_S16) >= n16) && (n32 == 0 || cb_free(CB_S32) >= n32)) {
                if (n16 | n32) {
                    read_side(o, p0 + sp, r0);
                }
                ++sp;
            }
        }
    }
}

struct NState {
    uint32_t wbase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr = 0;
    uint32_t kvx = 0;
};

// Depth-4 trid bank-striped weight feeder!
SMOL_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra((o.what == W_STATE) ? C_WSTATE : (C_WV0 + o.layer));
    const uint32_t off = mm_arena_off(o), g0 = mm_pair0(o, c.x) * nq;
    const uint32_t s0 = A + L.stage, dst = A + L.w;
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[nr - 1];
    constexpr uint32_t W_DEPTH = 4;
    auto issue = [&](uint32_t j) {
        const uint32_t g = g0 + j;
        noc_async_read_set_trid(1 + (j & 3u));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(g % N_BANKS, warena + off + (g / N_BANKS) * pb), s0 + (j & 3u) * pb, pb);
    };
    const uint32_t init_n = (pages < W_DEPTH) ? pages : W_DEPTH;
    for (uint32_t j = 0; j < init_n; ++j) {
        issue(j);
    }
    for (uint32_t j = 0; j < pages; ++j) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (j & 3u))) {
        }
        invalidate_l1_cache();
        wait_credits(S_W_RDY0, nr, st.wbase, j + 1);
        mcast_flag(
            c.colx, y0, c.colx, y1, nr, s0 + (j & 3u) * pb, dst + (j % L.w_slots) * pb, pb, S_SRC_W, S_W_VAL,
            (k << 16) + j + 1);
        if (j + W_DEPTH < pages) {
            issue(j + W_DEPTH);
        }
    }
    noc_async_read_set_trid(0);
    for (uint32_t r = 0; r < nr; ++r) {
        st.wbase[r] += pages;
    }
}

SMOL_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    cb_point(CB_X32, A + L.x32, 10, T32);
    cb_point(CB_R, A + L.r, NCG_V, T32);
    const uint32_t r = c.lin / NCG_V, c0 = (c.lin % NCG_V) * 10;
    cb_reserve_back(CB_X32, 10);
    const uint32_t ax = get_write_ptr(CB_X32);
    for (uint32_t t = 0; t < 10; ++t) {
        rdp(C_X_V, T32, r * V_D + c0 + t, ax + t * T32);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X32, 10);
    cb_reserve_back(CB_R, NCG_V);
    st.nr += NCG_V;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, NCG_V);
}

// 1D row KV multicast: core (x=r, y=g) reads ONLY key tile r of K/V head g from DRAM and multicasts along row g!
SMOL_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    uint32_t r = 0, g = 0;
    if (!v_attn_map(c.x, c.y, r, g)) {
        return;
    }
    const bool kv8 = ((o.layer & 1u) == 0);
    const uint32_t kvcb = kv8 ? CB_KV8 : CB_KV;
    const uint32_t kvtb = kv8 ? T8 : T16;
    cb_point(CB_Q, A + L.q, V_GQA * V_HD, T16);
    cb_point(kvcb, A + L.kv, 2 * PT * V_HD, kvtb);
    cb_point(CB_MSK, A + L.msk, PT, T16);
    const uint32_t k_arg = (o.layer & 1u) ? C_K_TMP : (C_KC0 + o.layer);
    const uint32_t v_arg = (o.layer & 1u) ? C_V_TMP : (C_VC0 + o.layer);
    cb_reserve_back(CB_Q, V_GQA * V_HD);
    cb_reserve_back(kvcb, 2 * PT * V_HD);
    cb_reserve_back(CB_MSK, PT);
    const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(kvcb), am = get_write_ptr(CB_MSK);
    for (uint32_t hh = 0; hh < V_GQA; ++hh) {
        const uint32_t h = g * V_GQA + hh;
        for (uint32_t d = 0; d < V_HD; ++d) {
            rdp(C_Q_V, T16, (h * MT + r) * V_HD + d, aq + (hh * V_HD + d) * T16);
        }
    }
    for (uint32_t t = 0; t < PT; ++t) {
        rdp(C_MASK, T16, r * PT + t, am + t * T16);
    }
    // Only read key tile t = r of KV head g! Store K in [d, t] layout for ONE ct=PT, rt=1 ROW_MOP Q@K^T!
    for (uint32_t d = 0; d < V_HD; ++d) {
        rdp(k_arg, kvtb, r * V_NKV + g * V_HD + d, akv + (d * PT + r) * kvtb);
        rdp(v_arg, kvtb, r * V_NKV + g * V_HD + d, akv + ((PT + r) * V_HD + d) * kvtb);
    }
    noc_async_read_barrier();
    if constexpr (PT > 1) {
        const uint32_t x0 = cra(C_NOCX0 + 0), x1 = cra(C_NOCX0 + PT - 1), yg = c.nocy[g];
        const uint32_t k0_off = (0 * PT + r) * kvtb;
        const uint32_t k1_off = (1 * PT + r) * kvtb;
        const uint32_t v_off = (PT + r) * V_HD * kvtb;
        noc_async_write_multicast(akv + k0_off, mcast_addr(x0, yg, x1, yg, akv + k0_off), kvtb, PT - 1, false);
        noc_async_write_multicast(akv + k1_off, mcast_addr(x0, yg, x1, yg, akv + k1_off), kvtb, PT - 1, false);
        noc_async_write_multicast(akv + v_off, mcast_addr(x0, yg, x1, yg, akv + v_off), V_HD * kvtb, PT - 1, false);
        noc_async_write_barrier();
        for (uint32_t pr = 0; pr < PT; ++pr) {
            if (pr != r) {
                inc_w(cra(C_NOCX0 + pr), yg, S_KVX);
            }
        }
        st.kvx += PT - 1;
        wait_ge(S_KVX, st.kvx);
    }
    cb_push_back(CB_Q, V_GQA * V_HD);
    cb_push_back(kvcb, 2 * PT * V_HD);
    cb_push_back(CB_MSK, PT);
}

SMOL_OS void embed_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_S16, A + L.s16, 10, T16);
    const uint32_t ids = A + L.tok;
    const uint32_t rm = A + L.rm;
    rdp(C_TOK, NTOK * 4, 0, ids);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t rt = c.lin / 3, grp = c.lin % 3;
    const auto emb = dram(C_EMB, 960 * 2);
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids);
    const uint32_t n_rows = (rt + 1 == LT) ? 31 : 32;
    for (uint32_t i = 0; i < n_rows; ++i) {
        noc_async_read(emb.get_noc_addr(tok[rt * 32 + i], grp * 640), rm + i * 640, 640);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    if (n_rows < 32) {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm + 31 * 640);
        for (uint32_t w = 0; w < 160; ++w) {
            z[w] = 0;
        }
    }
    cb_reserve_back(CB_S16, 10);
    const uint32_t dst = get_write_ptr(CB_S16);
    for (uint32_t r = 0; r < 32; ++r) {
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm + r * 640);
        for (uint32_t t = 0; t < 10; ++t) {
            for (uint32_t h = 0; h < 2; ++h) {
                volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    dst + t * T16 + (((r >> 4) * 2 + h) * 256 + (r & 15) * 16) * 2);
                const uint32_t s0 = (t * 32 + h * 16) / 2;
                for (uint32_t w = 0; w < 8; ++w) {
                    d[w] = src[s0 + w];
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(CB_S16, 10);
}

SMOL_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_ATTN) {
        uint32_t ar = 0, ag = 0;
        if (v_attn_map(c.x, c.y, ar, ag)) {
            kind = K_ATTN;
        }
    } else if (o.kind != K_NOP && c.lin < o.items) {
        kind = o.kind;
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
        d[OD_CT] = o.ct;
    }
    d[OD_WBF16] = o.wbf16;
    d[OD_EPI] = o.epi;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_IN08] = o.in0_8;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.o16, L.o8, L.o32, L.x32, L.scr, L.r,
                                L.q,   L.kv,  L.msk, L.ss,  L.m,   L.pl, L.op_, L.pm,  L.d};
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
                attn_read(o, c, L, A, st);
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
