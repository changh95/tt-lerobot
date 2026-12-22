// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (MOLMO_PREFIX) NCRISC (NoC 0):
//   - Interleaved text/image embedding lookup + tilize (no scaling)
//   - Weight feeders + MM receivers (MM_R and MM_S W_VDOWN, with fp32 residual reads for VO & VDOWN)
//   - Pre-RMSNorm reads
//   - Fused QK-Norm + RoPE reads (32 Q + 8 K heads, HD=4)
//   - GQA 4:1 Attention Q/K/V/2D-mask multi-item reads
#include "api/dataflow/dataflow_api.h"
#include "mp_defs.hpp"

using namespace molmo;
using namespace mp;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
MO_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
    uint32_t x, y, lin, wfx, wfy, ifx, ify, hubx, huby, colx, rowy, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
};

MO_OS void load_core(Core& c) {
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX);
    c.wfy = rta(R_WFY);
    c.ifx = rta(R_IFX);
    c.ify = rta(R_IFY);
    c.hubx = rta(R_HUBX);
    c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX);
    c.rowy = rta(R_ROWY);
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

MO_OS void read_res(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb;
    const uint32_t n32 = 2 * rp;
    cb_reserve_back(CB_S32, n32);
    uint32_t a32 = get_write_ptr(CB_S32);
    for (uint32_t r = 0; r < rp; ++r) {
        rdp(C_X_V, T32, (r0 + r) * V_D + 2 * p + 0, a32);
        rdp(C_X_V, T32, (r0 + r) * V_D + 2 * p + 1, a32 + T32);
        a32 += 2 * T32;
    }
    noc_async_read_barrier();
    cb_push_back(CB_S32, n32);
}

MO_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = mm_pairs(o, c.x), p0 = mm_pair0(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, r0 = c.y * rp, nq = mm_nq(o);
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq, itiles = rp * o.piece;
    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    cb_point(CB_IN0, A + L.in0, (o.mode == MM_S ? IN0_SLOTS : nq) * itiles, T16);
    const bool has_res = (o.epi == E_RES);
    if (has_res) {
        cb_point(CB_S32, A + L.s32, 4 * rp, T32);
    }
    const uint32_t fl = k << 16;
    const uint32_t spairs = has_res ? np : 0;
    const uint32_t n32 = has_res ? (2 * rp) : 0;
    uint32_t ic = 0, ip = 0, wc = 0, wp = 0, sp = 0;
    while (ip < nq || wp < wpages || sp < spairs) {
        if (o.mode == MM_R) {
            if (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
                cb_push_back(CB_IN0, itiles);
                ++ip;
            }
        } else {
            if (ic < nq && cb_free(CB_IN0) >= (ic - ip + 1) * itiles) {
                inc_w(c.ifx, c.ify, S_I_RDY0 + c.x);
                ++ic;
            }
            if (ip < ic && s_read(S_I_VAL) >= fl + ip + 1) {
                cb_push_back(CB_IN0, itiles);
                ++ip;
            }
        }
        if (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(wcb, pt);
            ++wp;
        }
        if (sp < spairs && cb_free(CB_S32) >= n32) {
            read_res(o, p0 + sp, r0);
            ++sp;
        }
    }
}

struct NState {
    uint32_t wbase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr = 0;
};

MO_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra((o.what == W_VQKV) ? (C_WV_QKV0 + o.layer) : (C_WV0 + o.layer));
    const uint32_t off = mm_arena_off(o), p0 = mm_pair0(o, c.x);
    const uint32_t s0 = A + L.stage, dst = A + L.w;
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[nr - 1];
    auto issue = [&](uint32_t j) {
        const uint32_t g = (o.mode == MM_S) ? ((p0 + (j % np)) * nq + (j / np)) : (p0 * nq + j);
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

MO_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    cb_point(CB_X32, A + L.x32, V_NORM_K, T32);
    cb_point(CB_R, A + L.r, NCG_V, T32);
    const uint32_t r = c.lin / NCG_V, grp = c.lin % NCG_V, c0 = grp * V_NORM_K;
    cb_reserve_back(CB_X32, V_NORM_K);
    const uint32_t ax = get_write_ptr(CB_X32);
    for (uint32_t t = 0; t < V_NORM_K; ++t) {
        rdp(C_X_V, T32, r * V_D + c0 + t, ax + t * T32);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X32, V_NORM_K);
    cb_reserve_back(CB_R, NCG_V);
    st.nr += NCG_V;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, NCG_V);
}

MO_OS void qk_rope_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_Q, A + L.q, V_HD, T16);
    cb_point(CB_S16, A + L.s16, 3 * V_HD, T16);
    const uint32_t k_layer_off = o.layer * MAX_PT * V_NKV;
    constexpr uint32_t HS_TOT = V_HQ + V_HKV;  // 40
    for (uint32_t it = c.lin; it < o.items; it += NCORES) {
        const uint32_t r = it / HS_TOT;
        const uint32_t hs = it % HS_TOT;
        const bool is_q = (hs < V_HQ);
        const uint32_t w_base = o.layer * VV_N + (is_q ? VV_QNORM : VV_KNORM);
        cb_reserve_back(CB_Q, V_HD);
        cb_reserve_back(CB_S16, 3 * V_HD);
        const uint32_t aq = get_write_ptr(CB_Q);
        const uint32_t as = get_write_ptr(CB_S16);
        for (uint32_t d = 0; d < V_HD; ++d) {
            if (is_q) {
                rdp(C_Q_V, T16, (hs * MT + r) * V_HD + d, aq + d * T16);
            } else {
                const uint32_t kh = hs - V_HQ;
                rdp(C_K_ALL, T16, k_layer_off + r * V_NKV + kh * V_HD + d, aq + d * T16);
            }
            rdp(C_VVEC, T16, w_base + d, as + d * T16);
            rdp(C_COS, T16, r * V_HD + d, as + (V_HD + d) * T16);
            rdp(C_SIN, T16, r * V_HD + d, as + (2 * V_HD + d) * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, V_HD);
        cb_push_back(CB_S16, 3 * V_HD);
    }
}

MO_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_Q, A + L.q, V_GQA * V_HD, T16);
    cb_point(CB_KV, A + L.kv, 2 * PT * V_HD, T16);
    cb_point(CB_MSK, A + L.msk, PT, T16);
    const uint32_t kv_layer_off = o.layer * MAX_PT * V_NKV;
    for (uint32_t it = c.lin; it < o.items; it += NCORES) {
        const uint32_t r = it / V_HKV, g = it % V_HKV;
        cb_reserve_back(CB_Q, V_GQA * V_HD);
        cb_reserve_back(CB_KV, 2 * PT * V_HD);
        cb_reserve_back(CB_MSK, PT);
        const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(CB_KV), am = get_write_ptr(CB_MSK);
        for (uint32_t hh = 0; hh < V_GQA; ++hh) {
            const uint32_t h = g * V_GQA + hh;
            for (uint32_t d = 0; d < V_HD; ++d) {
                rdp(C_Q_V, T16, (h * MT + r) * V_HD + d, aq + (hh * V_HD + d) * T16);
            }
        }
        for (uint32_t t = 0; t < PT; ++t) {
            rdp(C_MASK, T16, r * PT + t, am + t * T16);
            for (uint32_t d = 0; d < V_HD; ++d) {
                rdp(C_K_ALL, T16, kv_layer_off + t * V_NKV + g * V_HD + d, akv + (t * V_HD + d) * T16);
                rdp(C_V_ALL, T16, kv_layer_off + t * V_NKV + g * V_HD + d, akv + ((PT + t) * V_HD + d) * T16);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, V_GQA * V_HD);
        cb_push_back(CB_KV, 2 * PT * V_HD);
        cb_push_back(CB_MSK, PT);
    }
}

MO_OS void embed_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_S16, A + L.s16, 20, T16);
    const uint32_t ids = A + L.tok;
    const uint32_t rm = A + L.rm;
    rdp(C_TOK, P_TOK * 4, 0, ids);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t rt = c.lin / 4, grp = c.lin % 4;
    const auto emb = dram(C_EMB, 2560 * 2);
    const auto img_rm = dram(C_IMG_RM, 2560 * 2);
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids);

    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t pos = rt * 32 + i;
        const uint32_t tk = (pos < P_TOK) ? tok[pos] : 0u;
        if (tk & 0x80000000u) {
            const uint32_t slot = tk & 0x7FFFFFFFu;
            noc_async_read(img_rm.get_noc_addr(slot, grp * 1280), rm + i * 1280, 1280);
        } else {
            noc_async_read(emb.get_noc_addr(tk, grp * 1280), rm + i * 1280, 1280);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    cb_reserve_back(CB_S16, 20);
    const uint32_t dst = get_write_ptr(CB_S16);
    for (uint32_t r = 0; r < 32; ++r) {
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm + r * 1280);
        for (uint32_t t = 0; t < 20; ++t) {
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
    cb_push_back(CB_S16, 20);
}

MO_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    uint32_t nitems = 0;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if ((o.kind == K_QK_ROPE || o.kind == K_ATTN) && c.lin < o.items) {
        kind = o.kind;
        nitems = (o.items - c.lin + NCORES - 1) / NCORES;
    } else if (o.kind != K_NOP && c.lin < o.items) {
        kind = o.kind;
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
    d[OD_LAYER] = o.layer;
    d[OD_MODE] = o.mode;
    d[OD_RPB] = o.rpb;
    d[OD_KT] = o.kt;
    d[OD_PIECE] = o.piece;
    if (o.kind == K_MM) {
        d[OD_NP] = mm_pairs(o, c.x);
        d[OD_P0] = mm_pair0(o, c.x);
    }
    d[OD_EPI] = o.epi;
    d[OD_WBF16] = o.wbf16;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_NITEMS] = nitems;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.part, L.o16, L.o32, L.x32, L.scr, L.r,
                                L.q,   L.kv,  L.msk, L.ss,  L.m,    L.pl,  L.op_, L.pm,  L.d};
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
            case K_QK_ROPE:
                if (c.lin < o.items) {
                    qk_rope_read(o, c, L, A);
                }
                break;
            case K_ATTN:
                if (c.lin < o.items) {
                    attn_read(o, c, L, A);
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
