// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (NAT_PREFIX) NCRISC (NoC 0):
//   - Multimodal Embed Gather (Vision bf16 tiled + Text bf16 ROW_MAJOR + Pad zero -> X_V)
//   - Column-staggered depth-4 trid 8-bank bf16 weight feeders (y == WF_Y)
//   - Mode-R compute receivers + residual side reads
//   - RMSNorm (+ gamma + ShortConv valid mask)
//   - ShortConv reader (32 cores: B, C, X, conv_w)
//   - QK-RMSNorm + RoPE reader
//   - 64-core 1D row KV multicast FullAttention reader (8 KV heads x 8 workers)
#include "api/dataflow/dataflow_api.h"
#include "np_defs.hpp"

using namespace nat;
using namespace np;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
NAT_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
NAT_NOINL void wrp_nc(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_write_page(page, dram(arg, z), l1);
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

NAT_OS void load_core(Core& c) {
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

NAT_OS void run_embed(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t plen) {
    if (c.lin >= o.items) {
        return;
    }
    const uint32_t tok_l1 = A + L.stage;
    const uint32_t rm_l1 = A + L.s16;
    const uint32_t vis_l1 = A + L.q;
    const uint32_t out_l1 = A + L.o16;
    rdp(C_TOK, plen * 4, 0, tok_l1);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t rt = c.lin / NCG_P, grp = c.lin % NCG_P, c0 = grp * 8;
    const auto emb = dram(C_EMB, 1024 * 2);
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok_l1);

    // Find which vision row-tiles (vtr in 0..5) this row-tile references and load full 2KB tiles (64B-aligned!)
    uint32_t vis_mask = 0u;
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t tval = tok[rt * 32 + r];
        if (tval & TOK_FLAG_VISION) {
            const uint32_t vtr = (tval & 0x7FFFu) >> 5;
            vis_mask |= (1u << vtr);
        } else if (!(tval & TOK_FLAG_PAD)) {
            noc_async_read(emb.get_noc_addr(tval, grp * 512), rm_l1 + r * 512, 512);
        }
    }
    for (uint32_t vtr = 0; vtr < 6; ++vtr) {
        if (vis_mask & (1u << vtr)) {
            for (uint32_t t = 0; t < 8; ++t) {
                rdp(C_VIS_OUT, T16, vtr * P_D + c0 + t, vis_l1 + (vtr * 8 + t) * T16);
            }
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t tval = tok[rt * 32 + r];
        const uint32_t df = r >> 4, dr = r & 15u;
        if (tval & TOK_FLAG_PAD) {
            for (uint32_t t = 0; t < 8; ++t) {
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        out_l1 + t * T16 + (df * 2 + fc) * 512 + dr * 32);
                    for (uint32_t w = 0; w < 8; ++w) {
                        d[w] = 0;
                    }
                }
            }
        } else if (tval & TOK_FLAG_VISION) {
            const uint32_t vr = tval & 0x7FFFu;
            const uint32_t vtr = vr >> 5, vri = vr & 31u;
            const uint32_t sf = vri >> 4, sr = vri & 15u;
            for (uint32_t t = 0; t < 8; ++t) {
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        vis_l1 + (vtr * 8 + t) * T16 + (sf * 2 + fc) * 512 + sr * 32);
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        out_l1 + t * T16 + (df * 2 + fc) * 512 + dr * 32);
                    for (uint32_t w = 0; w < 8; ++w) {
                        d[w] = s[w];
                    }
                }
            }
        } else {
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm_l1 + r * 512);
            for (uint32_t t = 0; t < 8; ++t) {
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        out_l1 + t * T16 + (df * 2 + fc) * 512 + dr * 32);
                    const uint32_t s0 = t * 16 + fc * 8;
                    for (uint32_t w = 0; w < 8; ++w) {
                        d[w] = s[s0 + w];
                    }
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");
    for (uint32_t t = 0; t < 8; ++t) {
        wrp_nc(C_X_V, T16, rt * P_D + c0 + t, out_l1 + t * T16);
    }
    noc_async_write_barrier();
}

NAT_OS void read_side(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb;
    const uint32_t n16 = 2 * rp;
    cb_reserve_back(CB_S16, n16);
    uint32_t a = get_write_ptr(CB_S16);
    for (uint32_t r = 0; r < rp; ++r) {
        rdp(C_X_V, T16, (r0 + r) * P_D + 2 * p + 0, a);
        rdp(C_X_V, T16, (r0 + r) * P_D + 2 * p + 1, a + T16);
        a += 2 * T16;
    }
    noc_async_read_barrier();
    cb_push_back(CB_S16, n16);
}

NAT_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, r0 = c.y * rp, nq = mm_nq(o), p0 = mm_pair0(o, c.x);
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq, itiles = rp * o.piece;
    const bool has_res = (o.epi == E_RES);
    const uint32_t n16 = has_res ? (2 * rp) : 0u;
    cb_point(CB_W16, A + L.w, L.w_slots * pt, T16);
    cb_point(CB_IN0, A + L.in0, nq * itiles, T16);
    if (has_res) {
        cb_point(CB_S16, A + L.s16, 4 * rp, T16);
    }
    const uint32_t spairs = has_res ? np : 0u;
    const uint32_t fl = k << 16;
    uint32_t ip = 0, wc = 0, wp = 0, sp = 0;
    while (ip < nq || wp < wpages || sp < spairs) {
        while (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
            cb_push_back(CB_IN0, itiles);
            ++ip;
        }
        while (wc < wpages && cb_free(CB_W16) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        while (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(CB_W16, pt);
            ++wp;
        }
        if (sp < spairs && cb_free(CB_S16) >= n16) {
            read_side(o, p0 + sp, r0);
            ++sp;
        }
    }
}

struct NState {
    uint32_t wbase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr0 = 0;
    uint32_t kvx = 0;
};

NAT_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(C_WL0 + o.layer), off = mm_arena_off(o);
    uint32_t b_slot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t cx = 0; cx < c.x; ++cx) {
        const uint32_t pc = mm_pairs(o, cx) * nq;
        const uint32_t full = pc >> 3, rem = pc & 7u;
        for (uint32_t b = 0; b < 8; ++b) {
            b_slot[b] += full;
        }
        for (uint32_t r = 0; r < rem; ++r) {
            b_slot[(cx + r) & 7u] += 1;
        }
    }
    const uint32_t s0 = A + L.stage, dst = A + L.w;
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[nr - 1];
    constexpr uint32_t W_DEPTH = 4;
    auto issue = [&](uint32_t j) {
        const uint32_t b = (c.x + j) & 7u;
        const uint32_t s = b_slot[b] + (j >> 3);
        noc_async_read_set_trid(1 + (j & 7u));
        noc_async_read(get_noc_addr_from_bank_id<true>(b, warena + off + s * pb), s0 + (j & 7u) * pb, pb);
    };
    const uint32_t init_n = (pages < W_DEPTH) ? pages : W_DEPTH;
    for (uint32_t j = 0; j < init_n; ++j) {
        issue(j);
    }
    for (uint32_t j = 0; j < pages; ++j) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (j & 7u))) {
        }
        invalidate_l1_cache();
        if (j + W_DEPTH < pages) {
            issue(j + W_DEPTH);
        }
        wait_credits(S_W_RDY0, nr, st.wbase, j + 1);
        mcast_flag(
            c.colx, y0, c.colx, y1, nr, s0 + (j & 7u) * pb, dst + (j % L.w_slots) * pb, pb, S_SRC_W, S_W_VAL,
            (k << 16) + j + 1);
    }
    noc_async_read_set_trid(0);
    for (uint32_t r = 0; r < nr; ++r) {
        st.wbase[r] += pages;
    }
}

NAT_OS void rms_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    if (c.lin >= o.items) {
        return;
    }
    const uint32_t r = c.lin / NCG_P, grp = c.lin % NCG_P, c0 = grp * 8;
    const bool apply_mask = (o.what == W_VRMS1 && !is_full_layer(o.layer));
    const uint32_t nw_slot = (o.what == W_FINAL_RMS) ? (2 * P_L) : (2 * o.layer + (o.what == W_VRMS2 ? 1u : 0u));

    cb_point(CB_Q, A + L.q, 8, T16);
    cb_point(CB_S16, A + L.s16, 8, T16);
    cb_point(CB_R, A + L.r, NCG_P, T32);
    cb_reserve_back(CB_Q, 8);
    cb_reserve_back(CB_S16, 8);
    const uint32_t aq = get_write_ptr(CB_Q);
    const uint32_t as = get_write_ptr(CB_S16);
    for (uint32_t t = 0; t < 8; ++t) {
        rdp(C_X_V, T16, r * P_D + c0 + t, aq + t * T16);
        rdp(C_NORMW, T16, nw_slot * P_D + c0 + t, as + t * T16);
    }
    if (apply_mask) {
        cb_point(CB_MSK, A + L.msk, 1, T16);
        cb_reserve_back(CB_MSK, 1);
        rdp(C_CONVMASK, T16, r, get_write_ptr(CB_MSK));
    }
    noc_async_read_barrier();
    cb_push_back(CB_Q, 8);
    cb_push_back(CB_S16, 8);
    if (apply_mask) {
        cb_push_back(CB_MSK, 1);
    }
    cb_reserve_back(CB_R, NCG_P);
    st.nr0 += NCG_P;
    wait_ge(S_NR0, st.nr0);
    cb_push_back(CB_R, NCG_P);
}

NAT_OS void sconv_read(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t pt) {
    if (c.lin >= P_D) {
        return;
    }
    const uint32_t d = c.lin;
    const uint32_t cidx = conv_idx(o.layer);
    cb_point(CB_Q, A + L.q, pt, T16);
    cb_point(CB_MSK, A + L.msk, pt, T16);
    cb_point(CB_X, A + L.x, pt, T16);
    cb_point(CB_KV, A + L.kv, 1, T16);
    cb_reserve_back(CB_Q, pt);
    cb_reserve_back(CB_MSK, pt);
    cb_reserve_back(CB_X, pt);
    cb_reserve_back(CB_KV, 1);
    const uint32_t ab = get_write_ptr(CB_Q);
    const uint32_t ac = get_write_ptr(CB_MSK);
    const uint32_t ax = get_write_ptr(CB_X);
    for (uint32_t t = 0; t < pt; ++t) {
        rdp(C_BCX_B, T16, t * P_D + d, ab + t * T16);
        rdp(C_BCX_C, T16, t * P_D + d, ac + t * T16);
        rdp(C_BCX_X, T16, t * P_D + d, ax + t * T16);
    }
    rdp(C_CONVW, T16, cidx * P_D + d, get_write_ptr(CB_KV));
    noc_async_read_barrier();
    cb_push_back(CB_Q, pt);
    cb_push_back(CB_MSK, pt);
    cb_push_back(CB_X, pt);
    cb_push_back(CB_KV, 1);
}

NAT_OS void qknorm_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    if (c.lin >= o.items) {
        return;
    }
    const uint32_t aidx = full_idx(o.layer);
    cb_point(CB_Q, A + L.q, 2 * P_HD, T16);
    cb_point(CB_S16, A + L.s16, 2 * (P_HD + 4), T16);
    for (uint32_t it = c.lin; it < o.items; it += NCORES) {
        const uint32_t r = it / (P_HQ + P_HKV);
        const uint32_t hi = it % (P_HQ + P_HKV);
        const bool is_k = (hi >= P_HQ);
        const uint32_t h = is_k ? (hi - P_HQ) : hi;
        const uint32_t src_arg = is_k ? C_K_RAW : C_Q_RAW;
        const uint32_t n_tiles = is_k ? P_NKV : P_NQ;
        const uint32_t w_off = aidx * 4 + (is_k ? 2u : 0u);
        cb_reserve_back(CB_Q, P_HD);
        cb_reserve_back(CB_S16, P_HD + 4);
        const uint32_t aq = get_write_ptr(CB_Q);
        const uint32_t as = get_write_ptr(CB_S16);
        for (uint32_t d = 0; d < P_HD; ++d) {
            rdp(src_arg, T16, r * n_tiles + h * P_HD + d, aq + d * T16);
            rdp(C_QKNORM, T16, w_off + d, as + d * T16);
            rdp(C_COS_P, T16, r * P_HD + d, as + (P_HD + d) * T16);
            rdp(C_SIN_P, T16, r * P_HD + d, as + (P_HD + 2 + d) * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, P_HD);
        cb_push_back(CB_S16, P_HD + 4);
    }
}

NAT_OS void fattn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t pt, NState& st) {
    if (c.x >= 8 || c.y >= P_HKV) {
        return;
    }
    const uint32_t kh = c.y, g = c.x;
    const uint32_t aidx = full_idx(o.layer);
    const uint32_t kv_t = 2 * pt * P_HD;
    cb_point(CB_KV, A + L.kv, kv_t, T16);
    cb_point(CB_Q, A + L.q, 2 * P_HD, T16);
    cb_point(CB_MSK, A + L.msk, 2 * pt, T16);

    // 1. Cooperative 8-core 1D row read + multicast of K and V for KV head kh
    cb_reserve_back(CB_KV, kv_t);
    const uint32_t akv = get_write_ptr(CB_KV);
    const uint32_t v_off = pt * P_HD * T16;
    const uint32_t mx0 = cra(C_NOCX0 + 0), mx1 = cra(C_NOCX0 + 7), my = c.nocy[kh];
    for (uint32_t t = g; t < pt; t += 8) {
        for (uint32_t d = 0; d < P_HD; ++d) {
            rdp(C_KC0 + aidx, T16, t * P_NKV + kh * P_HD + d, akv + (t * P_HD + d) * T16);
            rdp(C_VC0 + aidx, T16, t * P_NKV + kh * P_HD + d, akv + v_off + (t * P_HD + d) * T16);
        }
    }
    noc_async_read_barrier();
    for (uint32_t t = g; t < pt; t += 8) {
        const uint32_t koff = akv + t * P_HD * T16;
        const uint32_t voff = akv + v_off + t * P_HD * T16;
        noc_async_write_multicast(koff, mcast_addr(mx0, my, mx1, my, koff), P_HD * T16, 7, false);
        noc_async_write_multicast(voff, mcast_addr(mx0, my, mx1, my, voff), P_HD * T16, 7, false);
    }
    noc_async_write_barrier();
    for (uint32_t pg = 0; pg < 8; ++pg) {
        if (pg != g) {
            inc_w(cra(C_NOCX0 + pg), my, S_KVX);
        }
    }
    st.kvx += 7;
    wait_ge(S_KVX, st.kvx);
    cb_push_back(CB_KV, kv_t);

    // 2. Stream this worker's assigned (qh_local, qt) queries
    for (uint32_t qi = g; qi < 2 * pt; qi += 8) {
        const uint32_t qh = 2 * kh + (qi / pt);
        const uint32_t qt = qi % pt;
        cb_reserve_back(CB_Q, P_HD);
        cb_reserve_back(CB_MSK, pt);
        const uint32_t aq = get_write_ptr(CB_Q);
        const uint32_t am = get_write_ptr(CB_MSK);
        for (uint32_t d = 0; d < P_HD; ++d) {
            rdp(C_Q_V, T16, qt * P_NQ + qh * P_HD + d, aq + d * T16);
        }
        for (uint32_t t = 0; t < pt; ++t) {
            rdp(C_MASK2D, T16, qt * pt + t, am + t * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, P_HD);
        cb_push_back(CB_MSK, pt);
    }
}

NAT_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t pt, uint32_t valid_len) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP, nitems = 0, arg0 = 0, arg1 = 0;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_RMS && c.lin < o.items) {
        kind = K_RMS;
        nitems = 1;
        arg0 = (o.what == W_VRMS1 && !is_full_layer(o.layer)) ? 1u : 0u;
    } else if (o.kind == K_SCONV && c.lin < P_D) {
        kind = K_SCONV;
        nitems = pt;
        arg0 = (valid_len > 0u) ? ((valid_len - 1u) >> 5) : 0u;  // t_last
    } else if (o.kind == K_QKNORM && c.lin < o.items) {
        kind = K_QKNORM;
        nitems = (o.items - c.lin + NCORES - 1) / NCORES;
    } else if (o.kind == K_FATTN && c.x < 8 && c.y < P_HKV) {
        kind = K_FATTN;
        uint32_t cnt = 0;
        for (uint32_t qi = c.x; qi < 2 * pt; qi += 8) {
            ++cnt;
        }
        nitems = cnt;
        arg0 = cnt;
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
    d[OD_LAYER] = o.layer;
    d[OD_RPB] = o.rpb;
    d[OD_KT] = o.kt;
    d[OD_PIECE] = o.piece;
    d[OD_NP] = mm_pairs(o, c.x);
    d[OD_NITEMS] = nitems;
    d[OD_EPI] = o.epi;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_ARG0] = arg0;
    d[OD_ARG1] = arg1;
    if (kind != K_NOP) {
        d[OD_A + OA_IN0] = A + L.in0;
        d[OD_A + OA_W] = A + L.w;
        d[OD_A + OA_S16] = A + L.s16;
        d[OD_A + OA_Q] = A + L.q;
        d[OD_A + OA_KV] = A + L.kv;
        d[OD_A + OA_MSK] = A + L.msk;
        d[OD_A + OA_X] = A + L.x;
        d[OD_A + OA_R] = A + L.r;
        d[OD_A + OA_O16] = A + L.o16;
        d[OD_A + OA_O32] = A + L.o32;
        d[OD_A + OA_SCR] = A + L.scr;
        d[OD_A + OA_IR] = A + L.ir;
        d[OD_A + OA_BX] = A + L.bx;
        d[OD_A + OA_SS] = A + L.ss;
        d[OD_A + OA_M] = A + L.m;
        d[OD_A + OA_PL] = A + L.pl;
        d[OD_A + OA_OP] = A + L.op_;
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(CB_OPD, 1);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
    constexpr uint32_t PLEN = get_compile_time_arg_val(CT_PLEN);
    constexpr uint32_t ARENA = get_compile_time_arg_val(CT_ARENA);

    Core c{};
    load_core(c);
    const uint32_t A = cbase(CB_ARENA);

    // Load 7 constant tiles (ONES, IDENT, ZERO, S1, S2, T1, T2) once into CB_CONST
    cb_reserve_back(CB_CONST, CST_CONV_N);
    const uint32_t ca = get_write_ptr(CB_CONST);
    for (uint32_t i = 0; i < CST_CONV_N; ++i) {
        rdp(C_CONST, T16, i, ca + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_CONV_N);

    // Wait for BRISC boot barrier (sem 1) — S_CTRL is already broadcast before sem 1!
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint32_t valid_len = s_ptr(S_CTRL)[0];

    NState st{};
    for (uint32_t op = 0; op < N_OPS; ++op) {
        const Op o = make_op(op, PT);
        const Lay L = layout_op(o, PT, ARENA);
        share_oplay(o, L, op);
        push_opd(o, L, c, A, PT, valid_len);
        switch (o.kind) {
            case K_EMBED: run_embed(o, c, L, A, PLEN); break;
            case K_MM:
                if (c.y == WF_Y) {
                    feed_w(o, c, L, A, op, st);
                } else if (c.y < o.nb) {
                    mm_receive(o, c, L, A, op);
                }
                break;
            case K_RMS: rms_read(o, c, L, A, st); break;
            case K_SCONV: sconv_read(o, c, L, A, PT); break;
            case K_QKNORM: qknorm_read(o, c, L, A); break;
            case K_FATTN: fattn_read(o, c, L, A, PT, st); break;
            default: break;
        }
        noc_async_full_barrier();
        *s_ptr(S_NCDONE) = op + 1;
        wait_ge(S_GO, op + 1);
    }
    noc_async_full_barrier();
}
