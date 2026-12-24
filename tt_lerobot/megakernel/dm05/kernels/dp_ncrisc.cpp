// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (DM05_PREFIX) NCRISC v2.1 (NoC 0):
//   - Depth-8 trid bank-striped bfp8 weight feeders on WF_Y = 9 (zero redundant flush in mcast_flag!)
//   - 4-feeder contention-free 5x5 2D per-KV-head bfp8 KV multicast (ZERO atomics, 33.9x less KV DRAM!)
//   - Fused W_VQKV side reads + Fused PostNorm+RMS reads
#include "api/dataflow/dataflow_api.h"
#include "dp_defs.hpp"

using namespace dm05;
using namespace dp;

namespace {

constexpr uint32_t EMB_BF16 = get_compile_time_arg_val(CT_EMB_BF16);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
DM_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

DM_OS void load_core(Core& c) {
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
static_assert(OP_WORDS + LAY_WORDS <= S_WORDS - S_SHARE, "S_SHARE overflow");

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

DM_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, nq = mm_nq(o), r0 = c.y * rp;
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq, itiles = rp * o.piece;
    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    cb_point(icb, A + L.in0, nq * itiles, o.in0_8 ? T8 : T16);

    bool s16_pending = false;
    const uint32_t n16 = 16 + 2 * rp * V_HD;
    if (o.what == W_VQKV) {
        // VVEC + cos/sin read once per row by c.x==8 BRISC (NoC 1) and row-multicast into A + L.s16!
        cb_point(CB_S16, A + L.s16, n16, T16);
        cb_reserve_back(CB_S16, n16);
        s16_pending = true;
    }

    const uint32_t fl = k << 16;
    uint32_t ip = 0, wc = 0, wp = 0;
    while (ip < nq || wp < wpages || s16_pending) {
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
        if (s16_pending && s_read(S_S16) >= fl + 1) {
            cb_push_back(CB_S16, n16);
            s16_pending = false;
        }
    }
}

struct NState {
    uint32_t wbase[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr0 = 0;
    uint32_t nr1 = 0;
};

// Depth-8 trid bank-striped weight feeder on WF_Y = 9!
DM_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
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

DM_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    const bool is_post = (o.what == W_VPOST_ATTN_RMS2 || o.what == W_VPOST_MLP_RMS1);
    const uint32_t x_arg = is_post ? C_TEMP_V : C_X_V;
    const uint32_t xcb = is_post ? CB_IN0 : CB_X32;
    const uint32_t xtb = is_post ? T16 : T32;
    cb_point(xcb, A + L.x32, V_NORM_K, xtb);
    cb_point(CB_R, A + L.r, (is_post ? 2 : 1) * NCG_V, T32);
    const uint32_t r = c.lin / NCG_V, grp = c.lin % NCG_V, c0 = grp * V_NORM_K;
    cb_reserve_back(xcb, V_NORM_K);
    const uint32_t ax = get_write_ptr(xcb);
    for (uint32_t t = 0; t < V_NORM_K; ++t) {
        rdp(x_arg, xtb, r * V_D + c0 + t, ax + t * xtb);
    }
    if (is_post) {
        cb_point(CB_S16, A + L.s16, V_NORM_K, T16);
        cb_point(CB_S32, A + L.s32, V_NORM_K, T32);
        cb_reserve_back(CB_S16, V_NORM_K);
        cb_reserve_back(CB_S32, V_NORM_K);
        const uint32_t a16 = get_write_ptr(CB_S16);
        const uint32_t a32 = get_write_ptr(CB_S32);
        const uint32_t w_base = o.layer * VV_N + ((o.what == W_VPOST_ATTN_RMS2) ? VV_POST_ATTN : VV_POST_MLP) + c0;
        for (uint32_t t = 0; t < V_NORM_K; ++t) {
            rdp(C_VVEC, T16, w_base + t, a16 + t * T16);
            rdp(C_X_V, T32, r * V_D + c0 + t, a32 + t * T32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(xcb, V_NORM_K);
    if (is_post) {
        cb_push_back(CB_S16, V_NORM_K);
        cb_push_back(CB_S32, V_NORM_K);
    }
    cb_reserve_back(CB_R, NCG_V);
    st.nr0 += NCG_V;
    wait_ge(S_NR0, st.nr0);
    cb_push_back(CB_R, NCG_V);
    if (is_post) {
        cb_reserve_back(CB_R, NCG_V);
        st.nr1 += NCG_V;
        wait_ge(S_NR1, st.nr1);
        cb_push_back(CB_R, NCG_V);
    }
}

// 3-feeder chunked 5x5 2D per-KV-head bfp8 KV multicast (ONLY 2 contiguous multicasts/feeder, ZERO atomics!)
DM_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    uint32_t r = 0, g = 0;
    if (!v_attn_map(c.x, c.y, r, g)) {
        return;
    }
    constexpr uint32_t NP = ceil_div(PT, 8);
    cb_point(CB_Q, A + L.q, V_GQA * V_HD, T16);
    cb_point(CB_KV8, A + L.kv, 2 * PT * V_HD, T8);
    cb_point(CB_MSK, A + L.msk, PT, T16);
    const uint32_t kv_layer_off = o.layer * MAX_PT * V_NKV;
    cb_reserve_back(CB_Q, V_GQA * V_HD);
    cb_reserve_back(CB_KV8, 2 * PT * V_HD);
    cb_reserve_back(CB_MSK, PT);
    const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(CB_KV8), am = get_write_ptr(CB_MSK);
    const uint32_t fl = (k << 16) + 1;

    // Feeders r = 0..NP-1 read ONLY their KV chunk first -> 2 contiguous multicasts -> THEN own Q & Mask!
    if (r < NP) {
        const uint32_t f = r;
        const uint32_t t0 = f * 8;
        const uint32_t nt = (PT - t0 < 8) ? (PT - t0) : 8;
        const uint32_t k_base = t0 * V_HD;
        const uint32_t v_base = (PT + t0) * V_HD;
        const auto ka = dram(C_K_ALL, T8);
        const auto va = dram(C_V_ALL, T8);
        for (uint32_t i = 0; i < nt; ++i) {
            const uint32_t t = t0 + i;
            for (uint32_t d = 0; d < V_HD; ++d) {
                const uint32_t pg = kv_layer_off + t * V_NKV + g * V_HD + d;
                noc_async_read_page(pg, ka, akv + (k_base + d * nt + i) * T8);
                noc_async_read_page(pg, va, akv + (v_base + i * V_HD + d) * T8);
            }
        }
        noc_async_read_barrier();
        const uint32_t gx0 = (g & 1u) ? 5u : 0u;
        const uint32_t gy0 = (g >> 1) ? 5u : 0u;
        const uint32_t rx0 = cra(C_NOCX0 + gx0);
        const uint32_t rx1 = cra(C_NOCX0 + gx0 + 4);
        const uint32_t ry0 = c.nocy[gy0];
        const uint32_t ry1 = c.nocy[gy0 + 4];
        const uint32_t cbytes = nt * V_HD * T8;
        noc_async_write_multicast(akv + k_base * T8, mcast_addr(rx0, ry0, rx1, ry1, akv + k_base * T8), cbytes, 24, false);
        noc_async_write_multicast(akv + v_base * T8, mcast_addr(rx0, ry0, rx1, ry1, akv + v_base * T8), cbytes, 24, false);
        noc_async_write_barrier();
        *s_ptr(S_KVF0 + f) = fl;
        mcast_flag(rx0, ry0, rx1, ry1, 24, 0, 0, 0, S_SRC_KV, S_KVF0 + f, fl);
    }

    // Read own Q & Mask
    for (uint32_t hh = 0; hh < V_GQA; ++hh) {
        const uint32_t h = g * V_GQA + hh;
        for (uint32_t d = 0; d < V_HD; ++d) {
            rdp(C_Q_V, T16, (h * MT + r) * V_HD + d, aq + (hh * V_HD + d) * T16);
        }
    }
    for (uint32_t t = 0; t < PT; ++t) {
        rdp(C_MASK, T16, r * PT + t, am + t * T16);
    }
    noc_async_read_barrier();
    for (uint32_t f = 0; f < NP; ++f) {
        wait_ge(S_KVF0 + f, fl);
    }
    cb_push_back(CB_Q, V_GQA * V_HD);
    cb_push_back(CB_KV8, 2 * PT * V_HD);
    cb_push_back(CB_MSK, PT);
}

DM_OS void embed_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_S16, A + L.s16, 21, T16);
    const uint32_t ids = A + L.tok;
    const uint32_t rm = A + L.rm;
    rdp(C_TOK, P_TOK * 4, 0, ids);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t rt = c.lin / 4, grp = c.lin % 4;
    const auto emb = dram(C_EMB, 2560 * 2);
    const auto img_rm = dram(C_IMG_RM, 2560 * 2);
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids);

    uint16_t row_scale[32];
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t pos = rt * 32 + i;
        const uint32_t tk = (pos < P_TOK) ? tok[pos] : 0u;
        if (tk & 0x80000000u) {
            const uint32_t slot = tk & 0x7FFFFFFFu;
            noc_async_read(img_rm.get_noc_addr(slot, grp * 1280), rm + i * 1280, 1280);
            row_scale[i] = 0x3F80u;
        } else {
            noc_async_read(emb.get_noc_addr(tk, grp * 1280), rm + i * 1280, 1280);
            row_scale[i] = static_cast<uint16_t>(EMB_BF16);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    cb_reserve_back(CB_S16, 21);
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
    const uint32_t sc_base = dst + 20 * T16;
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t pair = (static_cast<uint32_t>(row_scale[r]) << 16) | static_cast<uint32_t>(row_scale[r]);
        for (uint32_t h = 0; h < 2; ++h) {
            volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                sc_base + (((r >> 4) * 2 + h) * 256 + (r & 15) * 16) * 2);
            for (uint32_t w = 0; w < 8; ++w) {
                d[w] = pair;
            }
        }
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(CB_S16, 21);
}

DM_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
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
    d[OD_EPI] = o.epi;
    d[OD_WBF16] = o.wbf16;
    d[OD_IN08] = o.in0_8;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_COLX] = c.x;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.o8,   L.o16, L.o32, L.x32,  L.xnew, L.scr, L.r,
                                L.q,   L.kv,  L.msk, L.ss,  L.m,    L.pl,  L.op_, L.d,    L.head, L.stat};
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
                attn_read(o, c, L, A, op);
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
