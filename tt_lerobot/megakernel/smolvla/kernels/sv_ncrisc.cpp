// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (SMOL_VISION) NCRISC (NoC 0):
//   - Weight feeders (x, WF_Y): depth-4 trid 8-bank striped DRAM reads -> column multicast
//   - Compute cores: in0/weight receivers + sub-block side tiles (pos / bias / fp32 residual)
//   - Norm: 2-round NORM2 (108/110 cores active for 2-cam batched 192 items)
//   - Attention: double-buffered 2-cam Q/K/V read + 1D head-rectangle multicast
//   - Pixel-shuffle: double-buffered trid 4x4 tile-to-tile gather directly in L1
#include "api/dataflow/dataflow_api.h"
#include "api/debug/waypoint.h"
#include "sv_defs.hpp"

using namespace smol;
using namespace sv;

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
    uint32_t x, y, lin, wfx, wfy, ifx, ify, hubx, huby, colx, rowy, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
};

SMOL_OS void load_core(Core& c) {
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

FORCE_INLINE uint32_t w_arena_arg(const Op& o) {
    if (o.what == W_PATCH) {
        return C_WPATCH;
    }
    if (o.what == W_CONN) {
        return C_WCONN;
    }
    return C_WS0 + o.layer;
}

FORCE_INLINE uint32_t bias_page(const Op& o, uint32_t col) {
    switch (o.what) {
        case W_SQKV: return o.layer * SV_N + SV_BQKV + col;
        case W_SO: return o.layer * SV_N + SV_BO + col;
        case W_SFC1: return o.layer * SV_N + SV_BFC1 + col;
        case W_SFC2: return o.layer * SV_N + SV_BFC2 + col;
        default: return col;  // W_CONN (in C_BCONN)
    }
}

SMOL_OS void read_side_sub(const Op& o, uint32_t p, uint32_t r0_sub, uint32_t nr, uint32_t sub) {
    const uint32_t ct = o.ct;
    const uint32_t n16 = (o.epi == E_POS) ? (ct * nr) : ((sub == 0) ? ct : 0u);
    const uint32_t n32 = (o.epi == E_RES_BIAS) ? (ct * nr) : 0u;
    if (n16) {
        cb_reserve_back(CB_S16, n16);
        uint32_t a16 = get_write_ptr(CB_S16);
        if (o.epi == E_POS) {
            for (uint32_t r = 0; r < nr; ++r) {
                const uint32_t pos_row = (r0_sub + r) % S_M;
                for (uint32_t t = 0; t < ct; ++t) {
                    rdp(C_POS, T16, pos_row * S_D + ct * p + t, a16);
                    a16 += T16;
                }
            }
        } else {
            const uint32_t ba = (o.what == W_CONN) ? C_BCONN : C_SVEC;
            for (uint32_t t = 0; t < ct; ++t) {
                rdp(ba, T16, bias_page(o, ct * p + t), a16 + t * T16);
            }
        }
    }
    if (n32) {
        cb_reserve_back(CB_S32, n32);
        uint32_t a32 = get_write_ptr(CB_S32);
        for (uint32_t r = 0; r < nr; ++r) {
            for (uint32_t t = 0; t < ct; ++t) {
                rdp(C_X_S, T32, (r0_sub + r) * S_D + ct * p + t, a32);
                a32 += T32;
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
    const uint32_t rp = o.rpb, ct = o.ct, r0 = c.y * rp, nq = mm_nq(o);
    const uint32_t nsub = mm_nsub(ct, rp), nr = rp / nsub, nt = ct * nr;
    const uint32_t p0 = mm_pair0(o, c.x);
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq;
    const uint32_t itiles = rp * o.piece;
    const uint32_t isub = mm_in0_sub(o);
    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    cb_point(icb, A + L.in0, nq * itiles, o.in0_8 ? T8 : T16);
    cb_point(CB_S16, A + L.s16, L.s16_cap, T16);
    if (o.epi == E_RES_BIAS) {
        cb_point(CB_S32, A + L.s32, 2 * nt, T32);
    }
    const uint32_t fl = k << 16;
    const uint32_t n_side = np * nsub;
    uint32_t ip = 0, wc = 0, wp = 0, si = 0, sp = 0, sub = 0;
    while (ip < nq || wp < wpages || si < n_side) {
        if (ip < nq) {
            bool rdy = true;
            for (uint32_t u = 0; u < isub; ++u) {
                if (s_read(S_IV0 + ip * isub + u) < fl + 1) {
                    rdy = false;
                    break;
                }
            }
            if (rdy) {
                cb_push_back(icb, itiles);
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
        if (si < n_side) {
            const uint32_t n16 = (o.epi == E_POS) ? nt : ((sub == 0) ? ct : 0u);
            const uint32_t n32 = (o.epi == E_RES_BIAS) ? nt : 0u;
            if ((n16 == 0 || cb_free(CB_S16) >= n16) && (n32 == 0 || cb_free(CB_S32) >= n32)) {
                if (n16 | n32) {
                    read_side_sub(o, p0 + sp, r0 + sub * nr, nr, sub);
                }
                ++si;
                if (++sub == nsub) {
                    sub = 0;
                    ++sp;
                }
            }
        }
    }
}

struct NState {
    uint32_t wbase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr0 = 0;
    uint32_t nr1 = 0;
    uint32_t kvx = 0;
};

// Depth-4 trid bank-striped weight feeder!
SMOL_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(w_arena_arg(o)), off = mm_arena_off(o), g0 = mm_pair0(o, c.x) * nq;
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
    cb_point(CB_X32, A + L.x32, 16, T32);  // double-buffered across 2 rounds!
    cb_point(CB_R, A + L.r, 2 * 2 * NCG_S, T32);
    for (uint32_t it = c.lin; it < o.items; it += NNORM) {
        const bool hi = (it >= NNORM);
        const uint32_t r = it / NCG_S, c0 = (it % NCG_S) * 8;
        cb_reserve_back(CB_X32, 8);
        const uint32_t ax = get_write_ptr(CB_X32);
        for (uint32_t t = 0; t < 8; ++t) {
            rdp(C_X_S, T32, r * S_D + c0 + t, ax + t * T32);
        }
        noc_async_read_barrier();
        cb_push_back(CB_X32, 8);
        cb_reserve_back(CB_R, 2 * NCG_S);
        if (hi) {
            st.nr1 += NCG_S;
            wait_ge(S_NR1, st.nr1);
        } else {
            st.nr0 += NCG_S;
            wait_ge(S_NR0, st.nr0);
        }
        cb_push_back(CB_R, 2 * NCG_S);
    }
}

// Double-buffered BAT_CAMS bfp8 attention with K in [d, t] layout for ct=2, rt=4 block Q@K^T!
SMOL_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    uint32_t h = 0, g = 0;
    if (!s_attn_map(c.x, c.y, h, g)) {
        return;
    }
    cb_point(CB_Q, A + L.q, BAT_CAMS * 4 * S_HD, T8);
    cb_point(CB_KV, A + L.kv, BAT_CAMS * 2 * S_M * S_HD, T8);
    const uint32_t x0 = (h < 10) ? cra(C_NOCX0 + 0) : cra(C_NOCX0 + c.x);
    const uint32_t x1 = (h < 10) ? cra(C_NOCX0 + 7) : cra(C_NOCX0 + c.x);
    const uint32_t y0 = (h < 10) ? c.nocy[h] : c.nocy[0];
    const uint32_t y1 = (h < 10) ? c.nocy[h] : c.nocy[7];
    const uint32_t k0_off = (0 * S_M + g * 4) * T8;
    const uint32_t k1_off = (1 * S_M + g * 4) * T8;
    const uint32_t v_off = (2 * S_M + g * 4 * S_HD) * T8;
    for (uint32_t bc = 0; bc < BAT_CAMS; ++bc) {
        const uint32_t r0 = bc * S_M + g * 4;
        cb_reserve_back(CB_Q, 4 * S_HD);
        cb_reserve_back(CB_KV, 2 * S_M * S_HD);
        const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(CB_KV);
        for (uint32_t rr = 0; rr < 4; ++rr) {
            const uint32_t r_abs = r0 + rr;
            const uint32_t r_loc = g * 4 + rr;
            for (uint32_t d = 0; d < S_HD; ++d) {
                rdp(C_QKV_S, T8, r_abs * S_NQKV + h * S_HD + d, aq + (rr * S_HD + d) * T8);
                rdp(C_QKV_S, T8, r_abs * S_NQKV + S_D + h * S_HD + d, akv + (d * S_M + r_loc) * T8);
                rdp(C_QKV_S, T8, r_abs * S_NQKV + 2 * S_D + h * S_HD + d, akv + (2 * S_M + r_loc * S_HD + d) * T8);
            }
        }
        noc_async_read_barrier();
        noc_async_write_multicast(akv + k0_off, mcast_addr(x0, y0, x1, y1, akv + k0_off), 4 * T8, 7, false);
        noc_async_write_multicast(akv + k1_off, mcast_addr(x0, y0, x1, y1, akv + k1_off), 4 * T8, 7, false);
        noc_async_write_multicast(akv + v_off, mcast_addr(x0, y0, x1, y1, akv + v_off), 4 * S_HD * T8, 7, false);
        noc_async_write_barrier();
        for (uint32_t pg = 0; pg < S_ATT_G; ++pg) {
            if (pg != g) {
                const uint32_t px = (h < 10) ? cra(C_NOCX0 + pg) : cra(C_NOCX0 + c.x);
                const uint32_t py = (h < 10) ? c.nocy[h] : c.nocy[pg];
                inc_w(px, py, S_KVX);
            }
        }
        st.kvx += S_ATT_G - 1;
        wait_ge(S_KVX, st.kvx);
        cb_push_back(CB_Q, 4 * S_HD);
        cb_push_back(CB_KV, 2 * S_M * S_HD);
    }
}

// Double-buffered trid 4x4 pixel-shuffle: XN_S [BAT*32, 24] -> SHUF_S [BAT*2, 384]
SMOL_OS void run_pshuf(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t src_base[2] = {A + L.stage, A + L.stage + 4 * T16};
    const uint32_t dst_base[2] = {A + L.stage + 8 * T16, A + L.stage + 9 * T16};
    const auto in_acc = dram(C_XN_S, T16);
    const auto out_acc = dram(C_SHUF_S, T16);
    auto issue = [&](uint32_t it, uint32_t slot) {
        const uint32_t ro = it / S_SHUF_K;
        const uint32_t col = it % S_SHUF_K;
        const uint32_t blk = col / S_D;
        const uint32_t ct = col % S_D;
        const uint32_t dh = blk >> 2;
        noc_async_read_set_trid(1 + slot);
        for (uint32_t lh = 0; lh < 4; ++lh) {
            const uint32_t sr = ro * 16 + lh * 4 + dh;
            noc_async_read_page(sr * S_D + ct, in_acc, src_base[slot] + lh * T16);
        }
    };
    if (c.lin >= o.items) {
        return;
    }
    issue(c.lin, 0);
    uint32_t idx = 0;
    for (uint32_t it = c.lin; it < o.items; it += NCORES, ++idx) {
        const uint32_t slot = idx & 1u;
        const uint32_t next_it = it + NCORES;
        if (next_it < o.items) {
            issue(next_it, slot ^ 1u);
        }
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + slot)) {
        }
        invalidate_l1_cache();
        if (idx >= 2) {
            noc_async_writes_flushed();
        }
        const uint32_t col = it % S_SHUF_K;
        const uint32_t dw = (col / S_D) & 3u;
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base[slot]);
        for (uint32_t r_out = 0; r_out < 32; ++r_out) {
            const uint32_t lh = r_out >> 3;
            const uint32_t w_out = r_out & 7u;
            const uint32_t r_src = (w_out << 2) + dw;
            volatile tt_l1_ptr uint32_t* src =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_base[slot] + lh * T16);
            const uint32_t sb = (r_src >> 4) * 256 + (r_src & 15u) * 8;
            const uint32_t db = (r_out >> 4) * 256 + (r_out & 15u) * 8;
            for (uint32_t w = 0; w < 8; ++w) {
                dst[db + w] = src[sb + w];
                dst[db + 128 + w] = src[sb + 128 + w];
            }
        }
        asm volatile("fence" ::: "memory");
        noc_async_write_page(it, out_acc, dst_base[slot]);
    }
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
}

SMOL_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    uint32_t nitems = 0;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_NORM && c.lin < NNORM && c.lin < o.items) {
        kind = K_NORM;
        nitems = (o.items - c.lin + NNORM - 1) / NNORM;
    } else if (o.kind == K_ATTN) {
        uint32_t ah = 0, ag = 0;
        if (s_attn_map(c.x, c.y, ah, ag)) {
            kind = K_ATTN;
            nitems = BAT_CAMS;
        }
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
    d[OD_NITEMS] = nitems;
    d[OD_EPI] = o.epi;
    d[OD_WBF16] = o.wbf16;
    d[OD_IN08] = o.in0_8;
    d[OD_OUT8] = o.out_8;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_S16CAP] = L.s16_cap;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.o16, L.o32, L.x32, L.scr, L.r,
                                L.q,   L.kv,  L.ss,  L.m,   L.op_, L.pm,  L.pl,  L.d};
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
    uint32_t k = 0;
    for (uint32_t grp = 0; grp < N_GROUPS; ++grp) {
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
                    if (c.lin < NNORM && c.lin < o.items) {
                        norm_read(o, c, L, A, st);
                    }
                    break;
                case K_ATTN:
                    attn_read(o, c, L, A, st);
                    break;
                case K_SHUF:
                    run_pshuf(o, c, L, A);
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
