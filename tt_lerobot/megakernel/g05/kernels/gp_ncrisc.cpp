// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (G05_PREFIX) NCRISC (NoC 0):
//   - Multimodal Embed Gather (Text bf16->fp32 + Vision fp32 + Proprio fp32 + Pad zero)
//   - Weight feeders (y == WF_Y) + Mode-R compute receivers (y < nb) + side reads
//   - RMSNorm (+ GDN valid mask), Proprio LN, FullAttn QK-Norm + M-RoPE, 1-pass FullAttn
//   - GatedDeltaNet Conv1d + Scan readers (extracts A_i / B_i columns via integer uint16 broadcast!)
#include "api/dataflow/dataflow_api.h"
#include "gp_defs.hpp"

using namespace g05;
using namespace gp;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
G05_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
G05_NOINL void wrp_nc(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

G05_OS void load_core(Core& c) {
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

FORCE_INLINE uint32_t side16_n(const Op& o) { return (o.epi == E_BIAS || o.epi == E_BIAS_GELU_EXACT) ? 2 : 0; }
FORCE_INLINE uint32_t side32_n(const Op& o) { return (o.epi == E_RES) ? (2 * o.rpb) : 0; }

G05_OS void read_side(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb;
    const uint32_t n16 = side16_n(o), n32 = side32_n(o);
    if (n16) {
        cb_reserve_back(CB_S16, n16);
        const uint32_t a = get_write_ptr(CB_S16);
        const uint32_t arg = (o.what == W_PROP1) ? C_BPROP1 : C_BPROP2;
        rdp(arg, T16, 2 * p + 0, a);
        rdp(arg, T16, 2 * p + 1, a + T16);
    }
    if (n32) {
        cb_reserve_back(CB_S32, n32);
        uint32_t a = get_write_ptr(CB_S32);
        for (uint32_t r = 0; r < rp; ++r) {
            rdp(C_X_V, T32, (r0 + r) * P_D + 2 * p + 0, a);
            rdp(C_X_V, T32, (r0 + r) * P_D + 2 * p + 1, a + T32);
            a += 2 * T32;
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

G05_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, r0 = c.y * rp, nq = mm_nq(o), p0 = mm_pair0(o, c.x);
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq, itiles = rp * o.piece;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    cb_point(CB_IN0, A + L.in0, nq * itiles, T16);
    if (side16_n(o)) {
        cb_point(CB_S16, A + L.s16, 16, T16);
    }
    if (side32_n(o)) {
        cb_point(CB_S32, A + L.s32, 4 * rp, T32);
    }
    const bool has_side = (side16_n(o) || side32_n(o));
    const uint32_t spairs = has_side ? np : 0;
    const uint32_t fl = k << 16;
    uint32_t ip = 0, wc = 0, wp = 0, sp = 0;
    while (ip < nq || wp < wpages || sp < spairs) {
        if (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
            cb_push_back(CB_IN0, itiles);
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
            const uint32_t n16 = side16_n(o), n32 = side32_n(o);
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

G05_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(
        (o.what == W_PROP1)    ? C_WPROP1
        : (o.what == W_PROP2)  ? C_WPROP2
        : (o.what == W_GDN_AB) ? (C_WAB0 + gdn_idx(o.layer))
                               : (C_WL0 + o.layer));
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

G05_OS void rms_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    cb_point(CB_X32, A + L.x32, 8, T32);
    cb_point(CB_R, A + L.r, NCG_P, T32);
    const uint32_t r = c.lin / NCG_P, c0 = (c.lin % NCG_P) * 8;
    const bool apply_gdn_mask = (o.what == W_VRMS1 && !is_full_layer(o.layer));
    cb_reserve_back(CB_X32, 8);
    const uint32_t ax = get_write_ptr(CB_X32);
    for (uint32_t t = 0; t < 8; ++t) {
        rdp(C_X_V, T32, r * P_D + c0 + t, ax + t * T32);
    }
    if (apply_gdn_mask) {
        cb_point(CB_MSK, A + L.msk, 1, T16);
        cb_reserve_back(CB_MSK, 1);
        rdp(C_GDN_MASK, T16, r, get_write_ptr(CB_MSK));
    }
    noc_async_read_barrier();
    cb_push_back(CB_X32, 8);
    if (apply_gdn_mask) {
        cb_push_back(CB_MSK, 1);
    }
    cb_reserve_back(CB_R, NCG_P);
    st.nr += NCG_P;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, NCG_P);
}

G05_OS void ln_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    cb_point(CB_X32, A + L.x32, 8, T32);
    cb_point(CB_R, A + L.r, 2 * NCG_P, T32);
    const uint32_t c0 = c.lin * 8;
    cb_reserve_back(CB_X32, 8);
    const uint32_t ax = get_write_ptr(CB_X32);
    for (uint32_t t = 0; t < 8; ++t) {
        rdp(C_PROP_H, T32, c0 + t, ax + t * T32);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X32, 8);
    cb_reserve_back(CB_R, 2 * NCG_P);
    st.nr += NCG_P;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, 2 * NCG_P);
}

// Multimodal Embed Gather on NCRISC (fp32 direct tile output -> C_X_V):
// Each core handles (rt, grp): 32 rows x 8 col tiles (256 dims)!
G05_OS void run_embed(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t tok_l1 = A + L.stage;
    const uint32_t rm_l1 = A + L.s16;
    const uint32_t out_l1 = A + L.o32;
    rdp(C_TOK, P_LEN * 4, 0, tok_l1);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t rt = c.lin / NCG_P, grp = c.lin % NCG_P, c0 = grp * 8;
    const auto emb = dram(C_EMB, 2048 * 2);
    const auto vis = dram(C_VIS_OUT, T32);
    const auto prop = dram(C_PROP_OUT, T32);
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok_l1);

    // 1. Issue all DRAM reads for the 32 rows:
    //    - Text rows read bf16 into rm_l1[r * 512]
    //    - Vision & Proprio rows read fp32 64-byte face rows directly into out_l1!
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t tval = tok[rt * 32 + r];
        const uint32_t df = r >> 4, dr = r & 15u;
        if (tval & TOK_FLAG_VISION) {
            const uint32_t vr = tval & 0x7FFFu;
            const uint32_t vtr = vr >> 5, vri = vr & 31u;
            const uint32_t sf = vri >> 4, sr = vri & 15u;
            for (uint32_t t = 0; t < 8; ++t) {
                const uint32_t page = vtr * P_D + c0 + t;
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    const uint32_t soff = (sf * 2 + fc) * 1024 + sr * 64;
                    const uint32_t doff = (df * 2 + fc) * 1024 + dr * 64;
                    noc_async_read(vis.get_noc_addr(page, soff), out_l1 + t * T32 + doff, 64);
                }
            }
        } else if (tval & TOK_FLAG_PROPRIO) {
            for (uint32_t t = 0; t < 8; ++t) {
                const uint32_t page = c0 + t;
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    const uint32_t soff = fc * 1024;  // row 0 of PROP_OUT
                    const uint32_t doff = (df * 2 + fc) * 1024 + dr * 64;
                    noc_async_read(prop.get_noc_addr(page, soff), out_l1 + t * T32 + doff, 64);
                }
            }
        } else if (!(tval & TOK_FLAG_PAD)) {
            noc_async_read(emb.get_noc_addr(tval, grp * 512), rm_l1 + r * 512, 512);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    // 2. Convert text bf16 rows -> fp32 tiled & zero pad rows in out_l1:
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t tval = tok[rt * 32 + r];
        const uint32_t df = r >> 4, dr = r & 15u;
        if (tval & TOK_FLAG_PAD) {
            for (uint32_t t = 0; t < 8; ++t) {
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        out_l1 + t * T32 + (df * 2 + fc) * 1024 + dr * 64);
                    for (uint32_t w = 0; w < 16; ++w) {
                        d[w] = 0;
                    }
                }
            }
        } else if (!(tval & (TOK_FLAG_VISION | TOK_FLAG_PROPRIO))) {
            volatile tt_l1_ptr uint16_t* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rm_l1 + r * 512);
            for (uint32_t t = 0; t < 8; ++t) {
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        out_l1 + t * T32 + (df * 2 + fc) * 1024 + dr * 64);
                    const uint32_t s0 = t * 32 + fc * 16;
                    for (uint32_t w = 0; w < 16; ++w) {
                        d[w] = static_cast<uint32_t>(s[s0 + w]) << 16;
                    }
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");
    for (uint32_t t = 0; t < 8; ++t) {
        wrp_nc(C_X_V, T32, rt * P_D + c0 + t, out_l1 + t * T32);
    }
    noc_async_writes_flushed();
}

G05_OS void qknorm_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_Q, A + L.q, P_HD, T16);
    cb_point(CB_S16, A + L.s16, P_HD + 4, T16);
    const bool last_only_k = (o.what == W_FQKNORM_LAST);
    const uint32_t n_heads = last_only_k ? P_HKV : (P_HQ + P_HKV);
    const uint32_t r = c.lin / n_heads;
    const uint32_t h_idx = c.lin % n_heads;
    const bool is_k = last_only_k || (h_idx >= P_HQ);
    const uint32_t h = is_k ? (last_only_k ? h_idx : (h_idx - P_HQ)) : h_idx;
    const uint32_t fidx = full_idx(o.layer);

    cb_reserve_back(CB_Q, P_HD);
    cb_reserve_back(CB_S16, P_HD + 4);
    const uint32_t aq = get_write_ptr(CB_Q), as = get_write_ptr(CB_S16);
    const uint32_t src_arg = is_k ? C_K_RAW : C_Q_RAW;
    const uint32_t src_stride = is_k ? P_NKV : P_NQ;
    for (uint32_t d = 0; d < P_HD; ++d) {
        rdp(src_arg, T16, r * src_stride + h * P_HD + d, aq + d * T16);
        rdp(C_QKNORM, T16, fidx * 16 + (is_k ? 8 : 0) + d, as + d * T16);
    }
    rdp(C_COS, T16, r * 2 + 0, as + (P_HD + 0) * T16);
    rdp(C_SIN, T16, r * 2 + 0, as + (P_HD + 1) * T16);
    rdp(C_COS, T16, r * 2 + 1, as + (P_HD + 2) * T16);
    rdp(C_SIN, T16, r * 2 + 1, as + (P_HD + 3) * T16);
    noc_async_read_barrier();
    cb_push_back(CB_Q, P_HD);
    cb_push_back(CB_S16, P_HD + 4);
}

G05_OS void fattn_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_Q, A + L.q, 2 * P_HD, T16);
    cb_point(CB_KV, A + L.kv, 2 * PT * P_HD, T16);
    cb_point(CB_MSK, A + L.msk, PT, T16);
    const uint32_t r = c.lin / P_HQ, h = c.lin % P_HQ, g = h / P_GQA;
    const uint32_t fidx = full_idx(o.layer);

    cb_reserve_back(CB_Q, 2 * P_HD);
    cb_reserve_back(CB_KV, 2 * PT * P_HD);
    cb_reserve_back(CB_MSK, PT);
    const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(CB_KV), am = get_write_ptr(CB_MSK);
    for (uint32_t d = 0; d < P_HD; ++d) {
        rdp(C_Q_V, T16, r * P_NQ + h * P_HD + d, aq + d * T16);
        rdp(C_Z_V, T16, r * P_NQ + h * P_HD + d, aq + (P_HD + d) * T16);
    }
    for (uint32_t t = 0; t < PT; ++t) {
        rdp(C_MASK2D, T16, r * PT + t, am + t * T16);
        for (uint32_t d = 0; d < P_HD; ++d) {
            rdp(C_KC0 + fidx, T16, t * P_NKV + g * P_HD + d, akv + (t * P_HD + d) * T16);
            rdp(C_VC0 + fidx, T16, t * P_NKV + g * P_HD + d, akv + ((PT + t) * P_HD + d) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_Q, 2 * P_HD);
    cb_push_back(CB_KV, 2 * PT * P_HD);
    cb_push_back(CB_MSK, PT);
}

G05_OS void gdn_conv_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_Q, A + L.q, PT * GDN_HD, T16);
    cb_point(CB_KV, A + L.kv, 4 * GDN_HD, T16);
    const uint32_t h = c.lin / 3, comp = c.lin % 3;  // 0=Q, 1=K, 2=V
    const uint32_t src_arg = (comp == 0) ? C_Q_RAW : (comp == 1) ? C_K_RAW : C_V_RAW;
    const uint32_t gidx = gdn_idx(o.layer);
    const uint32_t col_base = comp * GDN_DT + h * GDN_HD;

    cb_reserve_back(CB_Q, PT * GDN_HD);
    cb_reserve_back(CB_KV, 4 * GDN_HD);
    const uint32_t ax = get_write_ptr(CB_Q), aw = get_write_ptr(CB_KV);
    for (uint32_t t = 0; t < PT; ++t) {
        for (uint32_t d = 0; d < GDN_HD; ++d) {
            rdp(src_arg, T16, t * GDN_DT + h * GDN_HD + d, ax + (t * GDN_HD + d) * T16);
        }
    }
    for (uint32_t tap = 0; tap < 4; ++tap) {
        for (uint32_t d = 0; d < GDN_HD; ++d) {
            rdp(C_CONVW, T16, gidx * GDN_CONV_TILES_PER_LAYER + tap * 192 + col_base + d, aw + (tap * GDN_HD + d) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_Q, PT * GDN_HD);
    cb_push_back(CB_KV, 4 * GDN_HD);
}

// Broadcast column `col` (0..31) of bf16 tile `src` across all 32 columns of bf16 tile `dst` (pure integer!)
FORCE_INLINE void bcast_col_bf16(uint32_t src_l1, uint32_t col, uint32_t dst_l1) {
    const uint32_t sfc = col >> 4;
    const uint32_t sc = col & 15u;
    for (uint32_t f_row = 0; f_row < 2; ++f_row) {
        volatile tt_l1_ptr uint16_t* s_face =
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src_l1 + (f_row * 2 + sfc) * 512);
        volatile tt_l1_ptr uint32_t* d_f0 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1 + (f_row * 2 + 0) * 512);
        volatile tt_l1_ptr uint32_t* d_f1 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1 + (f_row * 2 + 1) * 512);
        for (uint32_t r = 0; r < 16; ++r) {
            const uint16_t v = s_face[r * 16 + sc];
            const uint32_t vv = static_cast<uint32_t>(v) | (static_cast<uint32_t>(v) << 16);
            for (uint32_t w = 0; w < 8; ++w) {
                d_f0[r * 8 + w] = vv;
                d_f1[r * 8 + w] = vv;
            }
        }
    }
}

G05_OS void gdn_scan_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t h = c.lin;
    const uint32_t gidx = gdn_idx(o.layer);
    const uint32_t ab_stage = A + L.stage;

    cb_point(CB_S16, A + L.s16, 2, T16);
    cb_point(CB_Q, A + L.q, 4, T16);
    cb_point(CB_KV, A + L.kv, 4, T16);
    cb_point(CB_G_IN, A + L.gin, 12, T32);

    cb_reserve_back(CB_Q, 4);
    const uint32_t anw = get_write_ptr(CB_Q);
    for (uint32_t d = 0; d < 4; ++d) {
        rdp(C_GDNNW, T16, gidx * 4 + d, anw + d * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_Q, 4);

    for (uint32_t i = 0; i < PT; ++i) {
        cb_reserve_back(CB_G_IN, 12);
        cb_reserve_back(CB_S16, 2);
        cb_reserve_back(CB_KV, 4);
        const uint32_t af = get_write_ptr(CB_G_IN);
        const uint32_t aab = get_write_ptr(CB_S16);
        const uint32_t az = get_write_ptr(CB_KV);
        for (uint32_t d = 0; d < 4; ++d) {
            const uint32_t pg = i * GDN_DT + h * GDN_HD + d;
            rdp(C_GDN_Q, T32, pg, af + (0 + d) * T32);
            rdp(C_GDN_K, T32, pg, af + (4 + d) * T32);
            rdp(C_GDN_V, T32, pg, af + (8 + d) * T32);
            rdp(C_Z_V, T16, pg, az + d * T16);
        }
        rdp(C_AB_RAW, T16, i * 2 + 0, ab_stage);
        noc_async_read_barrier();
        invalidate_l1_cache();
        bcast_col_bf16(ab_stage, h, aab + 0 * T16);
        bcast_col_bf16(ab_stage, 16 + h, aab + 1 * T16);
        asm volatile("fence" ::: "memory");
        cb_push_back(CB_G_IN, 12);
        cb_push_back(CB_S16, 2);
        cb_push_back(CB_KV, 4);
    }
}

G05_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t gdn_neg_a, uint32_t gdn_dt_b) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    uint32_t a0 = 0, a1 = 0;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind != K_NOP && o.kind != K_EMBED && c.lin < o.items) {
        kind = o.kind;
        if (o.kind == K_RMS) {
            a0 = (o.what == W_VRMS1 && !is_full_layer(o.layer)) ? 1u : 0u;
        } else if (o.kind == K_GDN_CONV) {
            a0 = c.lin % 3;  // 0=Q, 1=K, 2=V
        } else if (o.kind == K_GDN_SCAN) {
            a0 = gdn_neg_a;
            a1 = gdn_dt_b;
        }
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
    d[OD_WBF16] = o.wbf16;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_ARG0] = a0;
    d[OD_ARG1] = a1;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.x32, L.r,  L.q,  L.kv, L.msk,
                                L.gin, L.o16, L.o32, L.ss,  L.m,   L.pl, L.scr, L.ir, L.irs,
                                L.g0,  L.g1,  L.g2,  L.g3,  L.g4,  L.g5, L.gl,  L.gu0};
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
    cb_reserve_back(CB_CONST, CST_GDN_N);
    for (uint32_t i = 0; i < CST_GDN_N; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_GDN_N);

    const uint32_t A = cbase(CB_ARENA);
    NState st;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        const Op o = describe(op);
        const Lay L = layout(o);
        share_oplay(o, L, op);
        uint32_t gdn_neg_a = 0, gdn_dt_b = 0;
        if (o.kind == K_GDN_SCAN && c.lin < GDN_H) {
            const uint32_t sc_l1 = A + L.stage + T16;
            rdp(C_GDNSC, 32 * 4, gdn_idx(o.layer), sc_l1);
            noc_async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sc_l1);
            gdn_neg_a = sc[c.lin];
            gdn_dt_b = sc[16 + c.lin];
        }
        push_opd(o, L, c, A, gdn_neg_a, gdn_dt_b);
        switch (o.kind) {
            case K_MM:
                if (c.y < o.nb) {
                    mm_receive(o, c, L, A, op);
                } else if (c.y == WF_Y) {
                    feed_w(o, c, L, A, op, st);
                }
                break;
            case K_RMS:
                if (c.lin < o.items) {
                    rms_read(o, c, L, A, st);
                }
                break;
            case K_LN:
                if (c.lin < o.items) {
                    ln_read(o, c, L, A, st);
                }
                break;
            case K_EMBED:
                if (c.lin < o.items) {
                    run_embed(o, c, L, A);
                }
                break;
            case K_QKNORM:
                if (c.lin < o.items) {
                    qknorm_read(o, c, L, A);
                }
                break;
            case K_FATTN:
                if (c.lin < o.items) {
                    fattn_read(o, c, L, A);
                }
                break;
            case K_GDN_CONV:
                if (c.lin < o.items) {
                    gdn_conv_read(o, c, L, A);
                }
                break;
            case K_GDN_SCAN:
                if (c.lin < o.items) {
                    gdn_scan_read(o, c, L, A);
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
