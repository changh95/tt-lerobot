// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (MOLMO_VISION) NCRISC (NoC 0):
//   - Depth-4 trid 8-bank striped weight feeders (Row 9!) + 100% MM_R compute receivers
//   - 96-core 1-round LayerNorm reads (NCG_S=2)
//   - 96-core (16x6) double-buffered 2-cam bfp8 SigLIP Attention (K in [d,t] layout!)
//   - 2-cam batched Pool2D Repack, Pool2D Attention, & Untilize
#include "api/dataflow/dataflow_api.h"
#include "mv_defs.hpp"

using namespace molmo;
using namespace mv;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
MO_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
MO_NOINL void wrp_nc(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, hubx, huby, colx, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
};

MO_OS void load_core(Core& c) {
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

FORCE_INLINE uint32_t w_arena_arg(const Op& o) {
    switch (o.what) {
        case W_PATCH: return C_WPATCH;
        case W_PQ: return C_WPQ;
        case W_PKV: return C_WPKV;
        case W_PO: return C_WPO;
        case W_PROJ_GU: return C_WPGU;
        case W_PROJ_W2:
        case W_PROJ_W2B: return C_WPW2;
        default: return C_WS0 + o.layer;
    }
}

FORCE_INLINE void bias_src(const Op& o, uint32_t col, uint32_t& arg, uint32_t& page) {
    switch (o.what) {
        case W_SQKV: arg = C_SVEC; page = o.layer * SV_N + SV_BQKV + col; break;
        case W_SO: arg = C_SVEC; page = o.layer * SV_N + SV_BO + col; break;
        case W_SFC1: arg = C_SVEC; page = o.layer * SV_N + SV_BFC1 + col; break;
        case W_SFC2: arg = C_SVEC; page = o.layer * SV_N + SV_BFC2 + col; break;
        case W_PQ: arg = C_AVEC; page = AV_BPQ + col; break;
        case W_PKV: arg = C_AVEC; page = AV_BPKV + col; break;
        case W_PO: arg = C_AVEC; page = AV_BPO + col; break;
        default: arg = C_AVEC; page = AV_BPW2 + col; break;  // W_PROJ_W2
    }
}

MO_OS void issue_side(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb, ct = o.ct;
    const uint32_t n16 = (o.epi == E_POS) ? (ct * rp) : ((o.epi == E_NONE || o.epi == E_SWIGLU) ? 0u : ct);
    const uint32_t nres = (o.epi == E_RES_BIAS) ? (ct * rp) : 0u;
    noc_async_read_set_trid(5);
    if (n16) {
        cb_reserve_back(CB_S16, n16);
        uint32_t a16 = get_write_ptr(CB_S16);
        if (o.epi == E_POS) {
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t pos_row = (r0 + r) % S_M;
                for (uint32_t t = 0; t < ct; ++t) {
                    rdp(C_POS, T16, pos_row * S_D + ct * p + t, a16);
                    a16 += T16;
                }
            }
        } else {
            for (uint32_t t = 0; t < ct; ++t) {
                uint32_t arg = 0, pg = 0;
                bias_src(o, ct * p + t, arg, pg);
                rdp(arg, T16, pg, a16 + t * T16);
            }
        }
    }
    if (nres) {
        cb_reserve_back(CB_RES16, nres);
        uint32_t ares = get_write_ptr(CB_RES16);
        for (uint32_t r = 0; r < rp; ++r) {
            for (uint32_t t = 0; t < ct; ++t) {
                rdp(C_X_S, T16, (r0 + r) * S_D + ct * p + t, ares);
                ares += T16;
            }
        }
    }
    noc_async_read_set_trid(0);
}

MO_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t rp = o.rpb, ct = o.ct, r0 = c.y * rp, nq = mm_nq(o);
    const uint32_t np = mm_pairs(o, c.x), p0 = mm_pair0(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq;
    const uint32_t itiles = rp * o.piece;
    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    cb_point(icb, A + L.in0, nq * itiles, o.in0_8 ? T8 : T16);
    const bool has_s16 = (o.epi != E_NONE && o.epi != E_SWIGLU);
    const uint32_t s16_cap = (o.epi == E_POS) ? (2 * ct * rp) : (4 * ct);
    if (has_s16) {
        cb_point(CB_S16, A + L.s16, s16_cap, T16);
    }
    if (o.epi == E_RES_BIAS) {
        cb_point(CB_RES16, A + L.s32, 2 * ct * rp, T16);
    }
    const uint32_t fl = k << 16;
    const uint32_t spairs = has_s16 ? np : 0;
    const uint32_t n16 = (o.epi == E_POS) ? (ct * rp) : (has_s16 ? ct : 0u);
    const uint32_t nres = (o.epi == E_RES_BIAS) ? (ct * rp) : 0u;
    uint32_t ip = 0, wc = 0, wp = 0, sp_iss = 0, sp_done = 0;
    bool side_inflight = false;
    while (ip < nq || wp < wpages || sp_done < spairs) {
        if (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
            cb_push_back(icb, itiles);
            ++ip;
        }
        while (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(wcb, pt);
            ++wp;
        }
        if (side_inflight && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 5)) {
            invalidate_l1_cache();
            if (n16) cb_push_back(CB_S16, n16);
            if (nres) cb_push_back(CB_RES16, nres);
            side_inflight = false;
            ++sp_done;
        }
        if (!side_inflight && sp_iss < spairs && (n16 == 0 || cb_free(CB_S16) >= n16) &&
            (nres == 0 || cb_free(CB_RES16) >= nres)) {
            issue_side(o, p0 + sp_iss, r0);
            side_inflight = true;
            ++sp_iss;
        }
    }
}

struct NState {
    uint32_t wbase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr = 0;
    uint32_t kvx = 0;
};

// Depth-8 trid bank-striped weight feeder (Row 9! All 8 DRAM banks in flight simultaneously!)
MO_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(w_arena_arg(o)), off = mm_arena_off(o), g0 = mm_pair0(o, c.x) * nq;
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

MO_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    cb_point(CB_X16, A + L.x32, S_NORM_K, T16);
    cb_point(CB_R, A + L.r, 2 * NCG_S, T32);
    const uint32_t r = c.lin / NCG_S, grp = c.lin % NCG_S, c0 = grp * S_NORM_K;
    cb_reserve_back(CB_X16, S_NORM_K);
    const uint32_t ax = get_write_ptr(CB_X16);
    for (uint32_t t = 0; t < S_NORM_K; ++t) {
        rdp(C_X_S, T16, r * S_D + c0 + t, ax + t * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X16, S_NORM_K);
    cb_reserve_back(CB_R, 2 * NCG_S);
    st.nr += NCG_S;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, 2 * NCG_S);
}

// 96-core (16 heads x 6 groups) double-buffered 2-cam bfp8 Attention (K in [d, t] layout!)
MO_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    uint32_t h = 0, g = 0;
    if (!s_attn_map(c.x, c.y, h, g)) {
        return;
    }
    cb_point(CB_Q8, A + L.q, BAT_CAMS * S_ATT_QR * S_HD, T8);
    cb_point(CB_KV8, A + L.kv, BAT_CAMS * 2 * S_M * S_HD, T8);

    uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    if (h < 10) {
        x0 = cra(C_NOCX0 + 0);
        x1 = cra(C_NOCX0 + 5);
        y0 = y1 = c.nocy[h];
    } else if (h < 15) {
        x0 = x1 = cra(C_NOCX0 + 6 + (h - 10));
        y0 = c.nocy[0];
        y1 = c.nocy[5];
    } else {
        x0 = cra(C_NOCX0 + 6);
        x1 = cra(C_NOCX0 + 7);
        y0 = c.nocy[6];
        y1 = c.nocy[8];
    }

    const uint32_t r_loc0 = g * S_ATT_QR;
    const uint32_t v_off = (S_M * S_HD + r_loc0 * S_HD) * T8;

    for (uint32_t bc = 0; bc < BAT_CAMS; ++bc) {
        const uint32_t r_abs0 = bc * S_M + r_loc0;
        cb_reserve_back(CB_Q8, S_ATT_QR * S_HD);
        cb_reserve_back(CB_KV8, 2 * S_M * S_HD);
        const uint32_t aq = get_write_ptr(CB_Q8), akv = get_write_ptr(CB_KV8);
        for (uint32_t rr = 0; rr < S_ATT_QR; ++rr) {
            const uint32_t r_abs = r_abs0 + rr;
            const uint32_t r_loc = r_loc0 + rr;
            for (uint32_t d = 0; d < S_HD; ++d) {
                rdp(C_QKV_S, T8, r_abs * S_NQKV + h * S_HD + d, aq + (rr * S_HD + d) * T8);
                rdp(C_QKV_S, T8, r_abs * S_NQKV + S_DCTX + h * S_HD + d, akv + (d * S_M + r_loc) * T8);
                rdp(C_QKV_S, T8, r_abs * S_NQKV + 2 * S_DCTX + h * S_HD + d, akv + ((S_M + r_loc) * S_HD + d) * T8);
            }
        }
        noc_async_read_barrier();
        for (uint32_t d = 0; d < S_HD; ++d) {
            const uint32_t k_off = (d * S_M + r_loc0) * T8;
            noc_async_write_multicast(akv + k_off, mcast_addr(x0, y0, x1, y1, akv + k_off), S_ATT_QR * T8, 5, false);
        }
        noc_async_write_multicast(akv + v_off, mcast_addr(x0, y0, x1, y1, akv + v_off), S_ATT_QR * S_HD * T8, 5, false);
        noc_async_write_barrier();
        for (uint32_t pg = 0; pg < S_ATT_G; ++pg) {
            if (pg != g) {
                uint32_t px = 0, py = 0;
                if (h < 10) {
                    px = cra(C_NOCX0 + pg);
                    py = c.nocy[h];
                } else if (h < 15) {
                    px = cra(C_NOCX0 + 6 + (h - 10));
                    py = c.nocy[pg];
                } else {
                    px = cra(C_NOCX0 + 6 + (pg & 1u));
                    py = c.nocy[6 + (pg >> 1)];
                }
                inc_w(px, py, S_KVX);
            }
        }
        st.kvx += S_ATT_G - 1;
        wait_ge(S_KVX, st.kvx);
        cb_push_back(CB_Q8, S_ATT_QR * S_HD);
        cb_push_back(CB_KV8, 2 * S_M * S_HD);
    }
}

// Pool2D repack: 72 cores loop bc = 0..BAT_CAMS-1
MO_OS void pool_repack(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t ct = c.lin;
    const bool is_late = (ct < S_D);
    const uint32_t src_arg = is_late ? C_X_S : C_X_L18;
    const uint32_t src_col = is_late ? ct : (ct - S_D);
    const uint32_t src_base = A + L.stage;

    cb_point(CB_IN0, A + L.in0, P_POOL_MT, T16);
    cb_point(CB_S16, A + L.s16, P_M, T16);

    for (uint32_t bc = 0; bc < BAT_CAMS; ++bc) {
        cb_reserve_back(CB_IN0, P_POOL_MT);
        cb_reserve_back(CB_S16, P_M);
        const uint32_t dst_base = get_write_ptr(CB_IN0);
        const uint32_t inv_base = get_write_ptr(CB_S16);

        for (uint32_t rt = 0; rt < S_M_VALID; ++rt) {
            rdp(src_arg, T16, (bc * S_M + rt) * S_D + src_col, src_base + rt * T16);
        }
        for (uint32_t r = 0; r < P_M; ++r) {
            rdp(C_PINVCNT, T16, r, inv_base + r * T16);
        }
        uint32_t* z = reinterpret_cast<uint32_t*>(dst_base);
        for (uint32_t w = 0; w < P_POOL_MT * (T16 / 4); ++w) {
            z[w] = 0;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        auto copy_row_bf16 = [&](uint32_t p, uint32_t slot, uint32_t d) {
            const uint32_t pt = p >> 5, pr = p & 31u;
            const uint32_t dt = slot * P_M + (d >> 5), dr = d & 31u;
            const uint32_t s_f = (pr >> 4) * 1024u + (pr & 15u) * 32u;
            const uint32_t d_f = (dr >> 4) * 1024u + (dr & 15u) * 32u;
            const uint32_t* sp0 = reinterpret_cast<const uint32_t*>(src_base + pt * T16 + s_f);
            uint32_t* dp0 = reinterpret_cast<uint32_t*>(dst_base + dt * T16 + d_f);
            const uint32_t* sp1 = sp0 + 128;
            uint32_t* dp1 = dp0 + 128;
            for (uint32_t w = 0; w < 8; ++w) {
                dp0[w] = sp0[w];
                dp1[w] = sp1[w];
            }
        };

        for (uint32_t pr = 0; pr < 14; ++pr) {
            const uint32_t r0 = 2 * pr, r1 = r0 + 1;
            for (uint32_t pc = 0; pc < 14; ++pc) {
                const uint32_t c0 = 2 * pc, c1 = c0 + 1;
                const uint32_t d = pr * 14 + pc;
                copy_row_bf16(r0 * 27 + c0, 0, d);
                if (c1 < 27) {
                    copy_row_bf16(r0 * 27 + c1, 1, d);
                }
                if (r1 < 27) {
                    copy_row_bf16(r1 * 27 + c0, 2, d);
                    if (c1 < 27) {
                        copy_row_bf16(r1 * 27 + c1, 3, d);
                    }
                }
            }
        }
        asm volatile("fence" ::: "memory");

        for (uint32_t slot = 0; slot < P_SLOTS; ++slot) {
            for (uint32_t r = 0; r < P_M; ++r) {
                const uint32_t idx = slot * P_M + r;
                wrp_nc(C_X_POOL, T16, (bc * P_POOL_MT + idx) * P_IN_D + ct, dst_base + idx * T16);
            }
        }
        noc_async_writes_flushed();
        cb_push_back(CB_IN0, P_POOL_MT);
        cb_push_back(CB_S16, P_M);
    }
}

MO_OS void pattn_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_Q, A + L.q, S_HD, T16);
    cb_point(CB_KV, A + L.kv, 2 * P_SLOTS * S_HD, T16);
    cb_point(CB_S16, A + L.s16, P_SLOTS, T16);
    for (uint32_t it = c.lin; it < o.items; it += NCORES) {
        const uint32_t bc = it / (P_M * S_HEADS);
        const uint32_t rem = it % (P_M * S_HEADS);
        const uint32_t r = rem / S_HEADS;
        const uint32_t h = rem % S_HEADS;
        cb_reserve_back(CB_Q, S_HD);
        cb_reserve_back(CB_KV, 2 * P_SLOTS * S_HD);
        cb_reserve_back(CB_S16, P_SLOTS);
        const uint32_t aq = get_write_ptr(CB_Q);
        const uint32_t akv = get_write_ptr(CB_KV);
        const uint32_t am = get_write_ptr(CB_S16);
        for (uint32_t d = 0; d < S_HD; ++d) {
            rdp(C_P_Q, T16, (bc * P_M + r) * S_DCTX + h * S_HD + d, aq + d * T16);
        }
        for (uint32_t j = 0; j < P_SLOTS; ++j) {
            const uint32_t row = bc * P_POOL_MT + j * P_M + r;
            rdp(C_PMASK, T16, r * P_SLOTS + j, am + j * T16);
            for (uint32_t d = 0; d < S_HD; ++d) {
                rdp(C_P_KV, T16, row * (2 * S_DCTX) + h * S_HD + d, akv + (j * S_HD + d) * T16);
                rdp(C_P_KV, T16, row * (2 * S_DCTX) + S_DCTX + h * S_HD + d,
                    akv + ((P_SLOTS + j) * S_HD + d) * T16);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, S_HD);
        cb_push_back(CB_KV, 2 * P_SLOTS * S_HD);
        cb_push_back(CB_S16, P_SLOTS);
    }
}

// Batched Untilize IMG_TILE [BAT*7*32, 80*32] -> IMG_RM [NUM_CAMS*196, 2560] ROW_MAJOR
MO_OS void run_untilize(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t cam0) {
    if (c.lin >= o.items) {
        return;
    }
    const uint32_t bc = c.lin / (P_M * 4);
    const uint32_t rem = c.lin % (P_M * 4);
    const uint32_t rt = rem / 4;
    const uint32_t grp = rem % 4;
    const uint32_t tile_base = A + L.stage;
    const uint32_t rm_base = tile_base + 20 * T16;
    for (uint32_t t = 0; t < 20; ++t) {
        rdp(C_IMG_TILE, T16, (bc * P_M + rt) * V_D + grp * 20 + t, tile_base + t * T16);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t row_lim = (rt == P_M - 1) ? (196 - (P_M - 1) * 32) : 32;
    for (uint32_t r = 0; r < row_lim; ++r) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(rm_base + r * 1280);
        const uint32_t f_off = (r >> 4) * 1024u + (r & 15u) * 32u;
        for (uint32_t t = 0; t < 20; ++t) {
            const uint32_t* s0 = reinterpret_cast<const uint32_t*>(tile_base + t * T16 + f_off);
            const uint32_t* s1 = s0 + 128;
            uint32_t* d0 = dst + t * 16;
            uint32_t* d1 = d0 + 8;
            for (uint32_t w = 0; w < 8; ++w) {
                d0[w] = s0[w];
                d1[w] = s1[w];
            }
        }
    }
    asm volatile("fence" ::: "memory");

    const auto out_rm = dram(C_IMG_RM, 2560 * 2);
    const uint32_t row0 = (cam0 + bc) * 196 + rt * 32;
    for (uint32_t r = 0; r < row_lim; ++r) {
        noc_async_write(rm_base + r * 1280, out_rm.get_noc_addr(row0 + r, grp * 1280), 1280);
    }
    noc_async_write_barrier();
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
    } else if (o.kind == K_NORM && c.lin < o.items) {
        kind = K_NORM;
    } else if (o.kind == K_ATTN) {
        uint32_t ah = 0, ag = 0;
        if (s_attn_map(c.x, c.y, ah, ag)) {
            kind = K_ATTN;
            nitems = BAT_CAMS;
        }
    } else if (o.kind == K_POOL_REPACK && c.lin < o.items) {
        kind = K_POOL_REPACK;
        nitems = BAT_CAMS;
    } else if (o.kind == K_PATTN && c.lin < o.items) {
        kind = K_PATTN;
        nitems = (o.items - c.lin + NCORES - 1) / NCORES;
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
    d[OD_RPB] = o.rpb;
    d[OD_KT] = o.kt;
    d[OD_PIECE] = o.piece;
    if (o.kind == K_MM) {
        d[OD_NP] = mm_pairs(o, c.x);
        d[OD_CT] = o.ct;
    }
    d[OD_EPI] = o.epi;
    d[OD_WBF16] = o.wbf16;
    d[OD_IN08] = o.in0_8;
    d[OD_OUT8] = o.out_8;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_NITEMS] = nitems;
    const uint32_t off[OA_N] = {L.in0, L.w, L.s16, L.s32, L.o16, L.o32, L.x32, L.scr,
                                L.r,   L.q, L.kv,  L.ss,  L.m,   L.op_, L.pl,  L.d};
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
    cb_reserve_back(CB_CONST, CST_N_VIS);
    for (uint32_t i = 0; i < CST_N_VIS; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N_VIS);

    const uint32_t A = cbase(CB_ARENA);
    NState st;
    uint32_t k = 0;
    for (uint32_t grp = 0; grp < N_GROUPS; ++grp) {
        const uint32_t cam0 = grp * BAT_CAMS;
        for (uint32_t op = 0; op < N_OPS_CAM; ++op, ++k) {
            const Op o = describe(op);
            const Lay L = layout(o);
            share_oplay(o, L, k);
            push_opd(o, L, c, A);
            switch (o.kind) {
                case K_MM:
                    if (c.y < o.nb) {
                        mm_receive(o, c, L, A, k);
                    } else if (c.y == WF_Y) {
                        feed_w(o, c, L, A, k, st);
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
                case K_POOL_REPACK:
                    if (c.lin < o.items) {
                        pool_repack(o, c, L, A);
                    }
                    break;
                case K_PATTN:
                    if (c.lin < o.items) {
                        pattn_read(o, c, L, A);
                    }
                    break;
                case K_UNTIL:
                    run_untilize(o, c, L, A, cam0);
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
