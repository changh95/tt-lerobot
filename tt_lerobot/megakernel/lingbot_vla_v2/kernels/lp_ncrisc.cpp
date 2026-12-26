// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (LBV2_PREFIX) NCRISC (NoC 0): weight feeders + 1D row KV mcast + TILE vision embed + DeepStack L0..2!
#include "api/dataflow/dataflow_api.h"
#include "lp_defs.hpp"

using namespace lbv2;
using namespace lp;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
LB_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, hubx, huby, colx, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
};

LB_OS void load_core(Core& c) {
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

LB_OS void issue_res(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb;
    const uint32_t nres = 2 * rp;
    noc_async_read_set_trid(5);
    cb_reserve_back(CB_RES16, nres);
    uint32_t ares = get_write_ptr(CB_RES16);
    for (uint32_t r = 0; r < rp; ++r) {
        rdp(C_X_V, T16, (r0 + r) * V_D + 2 * p + 0, ares);
        rdp(C_X_V, T16, (r0 + r) * V_D + 2 * p + 1, ares + T16);
        ares += 2 * T16;
    }
    noc_async_read_set_trid(0);
}

LB_OS void issue_qk_rope_side(const Op& o, uint32_t r0) {
    const uint32_t rp = o.rpb;
    const uint32_t n16 = 8 + 8 * rp;
    noc_async_read_set_trid(5);
    cb_reserve_back(CB_S16, n16);
    const uint32_t a = get_write_ptr(CB_S16);
    const uint32_t vbase = o.layer * VV_N;
    for (uint32_t d = 0; d < V_HD; ++d) {
        rdp(C_VVEC, T16, vbase + VV_QNORM + d, a + d * T16);
        rdp(C_VVEC, T16, vbase + VV_KNORM + d, a + (4 + d) * T16);
    }
    for (uint32_t r = 0; r < rp; ++r) {
        const uint32_t row = (r0 + r < PT) ? (r0 + r) : (PT - 1);
        for (uint32_t d = 0; d < V_HD; ++d) {
            rdp(C_COS, T16, row * V_HD + d, a + (8 + 8 * r + d) * T16);
            rdp(C_SIN, T16, row * V_HD + d, a + (8 + 8 * r + 4 + d) * T16);
        }
    }
    noc_async_read_set_trid(0);
}

LB_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = mm_pairs(o, c.x), p0 = mm_pair0(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, r0 = c.y * rp, nq = mm_nq(o);
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq, itiles = rp * o.piece;
    cb_point(CB_W8, A + L.w, L.w_slots * pt, T8);
    cb_point(CB_IN08, A + L.in0, nq * itiles, T8);
    const bool has_res = (o.epi == E_RES);
    const bool has_qkr = (o.epi == E_QK_ROPE);
    const uint32_t nres = has_res ? (2 * rp) : 0u;
    const uint32_t n16 = has_qkr ? (8 + 8 * rp) : 0u;
    if (has_res) {
        cb_point(CB_RES16, A + L.s32, 4 * rp, T16);
    }
    if (has_qkr) {
        cb_point(CB_S16, A + L.s16, n16, T16);
    }
    const uint32_t fl = k << 16;
    const uint32_t spairs = has_res ? np : (has_qkr ? 1u : 0u);
    uint32_t ip = 0, wc = 0, wp = 0, sp_iss = 0, sp_done = 0;
    bool side_inflight = false;
    while (ip < nq || wp < wpages || sp_done < spairs) {
        if (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
            cb_push_back(CB_IN08, itiles);
            ++ip;
        }
        while (wc < wpages && cb_free(CB_W8) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(CB_W8, pt);
            ++wp;
        }
        if (side_inflight && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 5)) {
            invalidate_l1_cache();
            if (has_res) cb_push_back(CB_RES16, nres);
            if (has_qkr) cb_push_back(CB_S16, n16);
            side_inflight = false;
            ++sp_done;
        }
        if (!side_inflight && sp_iss < spairs) {
            if (has_res && cb_free(CB_RES16) >= nres) {
                issue_res(o, p0 + sp_iss, r0);
                side_inflight = true;
                ++sp_iss;
            } else if (has_qkr) {
                issue_qk_rope_side(o, r0);
                side_inflight = true;
                ++sp_iss;
            }
        }
    }
}

struct NState {
    uint32_t wbase[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr = 0;
    uint32_t kvx = 0;
};

LB_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra((o.what == W_VQKV) ? (C_WV_QKV0 + o.layer) : (C_WV0 + o.layer));
    const uint32_t off = mm_arena_off(o), g0 = mm_pair0(o, c.x) * nq;
    const uint32_t s0 = A + L.stage, dst = A + L.w;
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[nr - 1];
    constexpr uint32_t W_DEPTH = 8;
    auto issue = [&](uint32_t j) {
        const uint32_t g = g0 + j;
        noc_async_read_set_trid(1 + (j & 7u));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(g % N_BANKS, warena + off + (g / N_BANKS) * pb), s0 + (j & 7u) * pb, pb);
    };
    const uint32_t init_n = (pages < W_DEPTH) ? pages : W_DEPTH;
    for (uint32_t j = 0; j < init_n; ++j) {
        issue(j);
    }
    for (uint32_t j = 0; j < pages; ++j) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (j & 7u))) {
        }
        invalidate_l1_cache();
        wait_credits(S_W_RDY0, nr, st.wbase, j + 1);
        mcast_flag(
            c.colx, y0, c.colx, y1, nr, s0 + (j & 7u) * pb, dst + (j % L.w_slots) * pb, pb, S_SRC_W, S_W_VAL,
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

LB_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    cb_point(CB_X16, A + L.x32, V_NORM_K, T16);
    cb_point(CB_R, A + L.r, NCG_V, T32);
    const uint32_t r = c.lin / NCG_V, grp = c.lin % NCG_V, c0 = grp * V_NORM_K;
    cb_reserve_back(CB_X16, V_NORM_K);
    const uint32_t ax = get_write_ptr(CB_X16);
    for (uint32_t t = 0; t < V_NORM_K; ++t) {
        rdp(C_X_V, T16, r * V_D + c0 + t, ax + t * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X16, V_NORM_K);
    cb_reserve_back(CB_R, NCG_V);
    st.nr += NCG_V;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, NCG_V);
}

LB_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    uint32_t c_idx = 0, g = 0;
    if (!v_attn_map(c.x, c.y, c_idx, g)) {
        return;
    }
    cb_point(CB_Q, A + L.q, 2 * V_GQA * V_HD, T8);
    cb_point(CB_KV8, A + L.kv, 2 * PT * V_HD, T8);
    cb_point(CB_MSK, A + L.msk, 2 * PT, T16);
    const uint32_t kv_layer_off = o.layer * MAX_PT * V_NKV;
    const uint32_t r0 = 2 * c_idx;

    cb_reserve_back(CB_Q, 2 * V_HD);
    cb_reserve_back(CB_KV8, 2 * PT * V_HD);
    cb_reserve_back(CB_MSK, 2 * PT);
    const uint32_t aq0 = get_write_ptr(CB_Q);
    const uint32_t akv = get_write_ptr(CB_KV8);
    const uint32_t am = get_write_ptr(CB_MSK);

    for (uint32_t rr = 0; rr < 2; ++rr) {
        const uint32_t t = r0 + rr;
        for (uint32_t d = 0; d < V_HD; ++d) {
            rdp(C_K_ALL, T8, kv_layer_off + t * V_NKV + g * V_HD + d, akv + (d * PT + t) * T8);
            rdp(C_V_ALL, T8, kv_layer_off + t * V_NKV + g * V_HD + d, akv + ((PT + t) * V_HD + d) * T8);
        }
    }
    for (uint32_t rr = 0; rr < 2; ++rr) {
        for (uint32_t t = 0; t < PT; ++t) {
            rdp(C_MASK, T16, (r0 + rr) * PT + t, am + (rr * PT + t) * T16);
        }
    }
    {
        const uint32_t h0 = g * V_GQA;
        for (uint32_t rr = 0; rr < 2; ++rr) {
            for (uint32_t d = 0; d < V_HD; ++d) {
                rdp(C_Q_V, T8, (h0 * MT + r0 + rr) * V_HD + d, aq0 + (rr * V_HD + d) * T8);
            }
        }
    }
    noc_async_read_barrier();

    const uint32_t x0 = cra(C_NOCX0 + 0), x1 = cra(C_NOCX0 + ATT_COLS - 1), yg = c.nocy[g];
    for (uint32_t d = 0; d < V_HD; ++d) {
        const uint32_t k_off = (d * PT + r0) * T8;
        noc_async_write_multicast(akv + k_off, mcast_addr(x0, yg, x1, yg, akv + k_off), 2 * T8, ATT_COLS - 1, false);
    }
    const uint32_t v_off = (PT + r0) * V_HD * T8;
    noc_async_write_multicast(akv + v_off, mcast_addr(x0, yg, x1, yg, akv + v_off), 2 * V_HD * T8, ATT_COLS - 1, false);
    noc_async_write_barrier();
    for (uint32_t pc = 0; pc < ATT_COLS; ++pc) {
        if (pc != c_idx) {
            inc_w(cra(C_NOCX0 + pc), yg, S_KVX);
        }
    }
    st.kvx += ATT_COLS - 1;
    wait_ge(S_KVX, st.kvx);

    cb_push_back(CB_KV8, 2 * PT * V_HD);
    cb_push_back(CB_MSK, 2 * PT);
    cb_push_back(CB_Q, 2 * V_HD);

    for (uint32_t hh = 1; hh < V_GQA; ++hh) {
        const uint32_t h = g * V_GQA + hh;
        cb_reserve_back(CB_Q, 2 * V_HD);
        const uint32_t aq = get_write_ptr(CB_Q);
        for (uint32_t rr = 0; rr < 2; ++rr) {
            for (uint32_t d = 0; d < V_HD; ++d) {
                rdp(C_Q_V, T8, (h * MT + r0 + rr) * V_HD + d, aq + (rr * V_HD + d) * T8);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, 2 * V_HD);
    }
}

// Helper: load up to 2 vision tile rows from `vis_arg` (TILE layout [N_vis, 2560] bf16) and copy into `dst` (CB_S16)!
LB_OS void embed_or_deepstack_read(const Op& o, const Core& c, const Lay& L, uint32_t A, bool is_deep) {
    const uint32_t rt = c.lin / 4, grp = c.lin % 4;
    const uint32_t ids = A + L.tok;
    const uint32_t rm = A + L.rm;
    const uint32_t vtmp = A + L.vis_tmp;

    rdp(C_TOK, P_TOK * 4, 0, ids);
    noc_async_read_barrier();
    invalidate_l1_cache();

    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids);

    // Find up to 2 distinct vision tile rows (vr0, vr1) referenced by rows rt*32 .. rt*32+31
    uint32_t vr0 = 0xFFFFFFFFu, vr1 = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t pos = rt * 32 + i;
        const uint32_t tk = (pos < P_TOK) ? tok[pos] : 0u;
        if (tk & 0x80000000u) {
            const uint32_t vr = (tk & 0x7FFFFFFFu) >> 5;
            if (vr0 == 0xFFFFFFFFu) {
                vr0 = vr;
            } else if (vr != vr0 && vr1 == 0xFFFFFFFFu) {
                vr1 = vr;
            }
        }
    }

    const uint32_t vis_arg = is_deep ? (C_DEEP0 + o.layer) : C_IMG_TILE;
    if (vr0 != 0xFFFFFFFFu) {
        for (uint32_t t = 0; t < 20; ++t) {
            rdp(vis_arg, T16, vr0 * V_D + grp * 20 + t, vtmp + t * T16);
        }
    }
    if (vr1 != 0xFFFFFFFFu) {
        for (uint32_t t = 0; t < 20; ++t) {
            rdp(vis_arg, T16, vr1 * V_D + grp * 20 + t, vtmp + (20 + t) * T16);
        }
    }

    if (is_deep) {
        // Also read existing x_v into CB_X16 for residual addition (x_v + deepstack)!
        cb_point(CB_X16, A + L.x32, 20, T16);
        cb_reserve_back(CB_X16, 20);
        const uint32_t ax = get_write_ptr(CB_X16);
        for (uint32_t t = 0; t < 20; ++t) {
            rdp(C_X_V, T16, rt * V_D + grp * 20 + t, ax + t * T16);
        }
    } else {
        const auto emb = dram(C_EMB, 2560 * 2);
        const auto alq = dram(C_ALIGN_Q, 2560 * 2);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t pos = rt * 32 + i;
            const uint32_t tk = (pos < P_TOK) ? tok[pos] : 0u;
            if (tk & 0x80000000u) {
                continue;
            } else if (tk & 0x40000000u) {
                const uint32_t qi = tk & 0x3FFFFFFFu;
                noc_async_read(alq.get_noc_addr(qi, grp * 1280), rm + i * 1280, 1280);
            } else {
                noc_async_read(emb.get_noc_addr(tk, grp * 1280), rm + i * 1280, 1280);
            }
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    if (is_deep) {
        cb_push_back(CB_X16, 20);
    }

    cb_point(CB_S16, A + L.s16, 20, T16);
    cb_reserve_back(CB_S16, 20);
    const uint32_t dst = get_write_ptr(CB_S16);

    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t pos = rt * 32 + r;
        const uint32_t tk = (pos < P_TOK) ? tok[pos] : 0u;
        const uint32_t dst_foff = (r >> 4) * 1024u + (r & 15u) * 32u;
        if (tk & 0x80000000u) {
            const uint32_t slot = tk & 0x7FFFFFFFu;
            const uint32_t vr = slot >> 5;
            const uint32_t sr = slot & 31u;
            const uint32_t vbase = vtmp + ((vr == vr0) ? 0u : (20u * T16));
            const uint32_t src_foff = (sr >> 4) * 1024u + (sr & 15u) * 32u;
            for (uint32_t t = 0; t < 20; ++t) {
                uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + t * T16 + dst_foff);
                uint32_t* d1 = d0 + 128;
                const uint32_t* s0 = reinterpret_cast<const uint32_t*>(vbase + t * T16 + src_foff);
                const uint32_t* s1 = s0 + 128;
                for (uint32_t w = 0; w < 8; ++w) {
                    d0[w] = s0[w];
                    d1[w] = s1[w];
                }
            }
        } else if (is_deep) {
            for (uint32_t t = 0; t < 20; ++t) {
                uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + t * T16 + dst_foff);
                uint32_t* d1 = d0 + 128;
                for (uint32_t w = 0; w < 8; ++w) {
                    d0[w] = 0u;
                    d1[w] = 0u;
                }
            }
        } else {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(rm + r * 1280);
            for (uint32_t t = 0; t < 20; ++t) {
                uint32_t* d0 = reinterpret_cast<uint32_t*>(dst + t * T16 + dst_foff);
                uint32_t* d1 = d0 + 128;
                const uint32_t* s0 = src + t * 16;
                const uint32_t* s1 = s0 + 8;
                for (uint32_t w = 0; w < 8; ++w) {
                    d0[w] = s0[w];
                    d1[w] = s1[w];
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(CB_S16, 20);
}

LB_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_ATTN) {
        uint32_t ci = 0, ag = 0;
        if (v_attn_map(c.x, c.y, ci, ag)) {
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
        if (o.what == W_VQKV) {
            d[OD_QKN] = vqkv_qk_n(c.x);
            d[OD_QK0] = vqkv_qk_0(c.x);
            d[OD_VN] = vqkv_v_n(c.x);
        }
    }
    d[OD_EPI] = o.epi;
    d[OD_WSLOTS] = L.w_slots;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.o16, L.o8, L.o32, L.x32, L.scr,
                                L.r,   L.q,   L.kv,  L.msk, L.ss,  L.m,  L.pl,  L.op_, L.d};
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
    cb_reserve_back(CB_CONST, CST_N_BASE);
    for (uint32_t i = 0; i < CST_N_BASE; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N_BASE);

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
                    embed_or_deepstack_read(o, c, L, A, false);
                }
                break;
            case K_DEEPSTACK:
                if (c.lin < o.items) {
                    embed_or_deepstack_read(o, c, L, A, true);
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
