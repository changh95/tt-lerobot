// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (EVO_VISION) NCRISC (NoC 0) — Batched Multi-Cam + Unfused W_VFC2 (bfp8 H_S):
//   - Weight feeders (x, WF_Y=9): read & multicast weights ONCE across all NUM_CAMS cameras!
//   - W_VFC2 (MM_S): 4-quarter K-streaming with double-buffered bfp8 in0 & row-local credits
//   - W_VLN1/2: zero-exchange NCG_V=1 on 66 cores for 2 cams (no peer waits!)
//   - W_VATTN: 32 heads x 3 contiguous adjacent peers (1-2 hop K/V exchange!)
//   - W_PSHUF: double-buffered async reads & writes across all cameras
#include "api/dataflow/dataflow_api.h"
#include "ev_defs.hpp"

using namespace evo;
using namespace ev;

namespace {

constexpr uint32_t NUM_CAMS = NUM_CAMS_CT;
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

FORCE_INLINE uint32_t w_arena_arg(const Op& o) {
    if (o.what == W_PATCH) {
        return C_WPATCH;
    }
    if (o.what == W_PROJ1) {
        return C_WPROJ1;
    }
    if (o.what == W_PROJ2) {
        return C_WPROJ2;
    }
    return C_WV0 + o.layer;
}

FORCE_INLINE uint32_t bias_page(const Op& o, uint32_t col) {
    switch (o.what) {
        case W_VQKV: return o.layer * VV_N + VV_BQKV + col;
        case W_VO: return o.layer * VV_N + VV_BO + col;
        case W_VFC1: return o.layer * VV_N + VV_BFC1 + col;
        case W_VFC2: return o.layer * VV_N + VV_BFC2 + col;
        default: return col;
    }
}

struct NState {
    uint32_t wbase[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr = 0;
    uint32_t kvx = 0;
    uint32_t irdy = 0;
};

EVO_OS void read_s16_pair(const Op& o, uint32_t p, uint32_t band_y) {
    if (o.epi == E_POS) {
        // E_POS: 4 rows x 2 cols = 8 tiles (IDENTICAL across all cameras -> read ONCE per pair!)
        cb_reserve_back(CB_S16, 8);
        uint32_t a16 = get_write_ptr(CB_S16);
        const uint32_t r0 = band_y * V_RPB;
        for (uint32_t r = 0; r < V_RPB; ++r) {
            const uint32_t row = (r0 + r < V_M) ? (r0 + r) : (V_M - 1u);
            rdp(C_POS, T16, row * V_D + 2 * p + 0, a16);
            rdp(C_POS, T16, row * V_D + 2 * p + 1, a16 + T16);
            a16 += 2 * T16;
        }
        noc_async_read_barrier();
        cb_push_back(CB_S16, 8);
    } else if (mm_is_col1(o.what)) {
        cb_reserve_back(CB_S16, 1);
        const uint32_t a16 = get_write_ptr(CB_S16);
        rdp(C_VVEC, T16, bias_page(o, p), a16);
        noc_async_read_barrier();
        cb_push_back(CB_S16, 1);
    } else {
        cb_reserve_back(CB_S16, 2);
        const uint32_t a16 = get_write_ptr(CB_S16);
        const uint32_t ba = (o.what == W_PROJ1) ? C_BPROJ1 : ((o.what == W_PROJ2) ? C_BPROJ2 : C_VVEC);
        rdp(ba, T16, bias_page(o, 2 * p + 0), a16);
        rdp(ba, T16, bias_page(o, 2 * p + 1), a16 + T16);
        noc_async_read_barrier();
        cb_push_back(CB_S16, 2);
    }
}

EVO_OS void read_s32_sub(const Op& o, uint32_t p, uint32_t band_y, uint32_t sub) {
    const uint32_t r0 = band_y * V_RPB;
    if (mm_is_col1(o.what)) {
        const uint32_t rp = o.rpb;
        cb_reserve_back(CB_S32, rp);
        uint32_t a16 = get_write_ptr(CB_S32);
        for (uint32_t i = 0; i < rp; ++i) {
            const uint32_t cam = i / V_RPB;
            const uint32_t rc = i % V_RPB;
            const uint32_t row = cam * V_M + ((r0 + rc < V_M) ? (r0 + rc) : (V_M - 1u));
            rdp(C_X_S, T16, row * V_D + p, a16 + i * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_S32, rp);
        return;
    }
    cb_reserve_back(CB_S32, 2u * V_RPB);
    uint32_t a16 = get_write_ptr(CB_S32);
    const uint32_t cam_off = sub * V_M;
    for (uint32_t r = 0; r < V_RPB; ++r) {
        const uint32_t row = cam_off + ((r0 + r < V_M) ? (r0 + r) : (V_M - 1u));
        rdp(C_X_S, T16, row * V_D + 2 * p + 0, a16);
        rdp(C_X_S, T16, row * V_D + 2 * p + 1, a16 + T16);
        a16 += 2 * T16;
    }
    noc_async_read_barrier();
    cb_push_back(CB_S32, 2u * V_RPB);
}

EVO_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, ct = mm_ct(o.what), sub_r = mm_sub_r(o.what, rp);
    const uint32_t n_sub = rp / sub_r;
    const uint32_t nq = mm_nq(o), n_kb = o.n_kb, p0 = mm_pair0(o, c.x);
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t pt = mm_page_tiles(o), wpages = n_kb * np * nq;
    const bool in0_8 = in0_is_bfp8(o.what);
    const uint32_t icb = in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t itiles = rp * o.piece;
    const uint32_t q_tiles = rp * o.kt;

    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    if (in0_8) {
        cb_point(CB_IN08, A + L.in0, L.in0_slots * q_tiles, T8);
    } else {
        cb_point(CB_IN0, A + L.in0, q_tiles, T16);
    }
    const uint32_t n16 = (o.epi == E_POS) ? 8u : ct;
    cb_point(CB_S16, A + L.s16, (o.mode == MM_S) ? 4u : 16u, T16);
    const bool has_s32 = (o.epi == E_RES_BIAS);
    if (has_s32) {
        cb_point(CB_S32, A + L.s32, 2u * ct * sub_r, T16);
    }

    const uint32_t fl = k << 16;
    const uint32_t total_ip = n_kb * nq;
    const uint32_t total_s32 = has_s32 ? (np * n_sub) : 0u;
    uint32_t ip = 0, wc = 0, wp = 0, s16_p = 0, s32_p = 0;
    // For MM_S: track per-quarter in0 slot credits to row leader (0, c.y)
    uint32_t ic_kb = L.in0_slots;  // first L.in0_slots quarters are already free at op start!
    uint32_t ip_kb = 0;
    uint32_t lead_unlocked = L.in0_slots;

    while (ip < total_ip || wp < wpages || s16_p < np || s32_p < total_s32 ||
           (o.mode == MM_S && c.x == 0u && lead_unlocked < n_kb)) {
        if (ip < total_ip) {
            const uint32_t kb = ip / nq;
            const uint32_t q = ip % nq;
            if (s_read(S_IV0 + q) >= fl + kb + 1u) {
                cb_push_back(icb, itiles);
                ++ip;
                if (q + 1u == nq) {
                    ++ip_kb;
                }
            }
        }
        if (o.mode == MM_S) {
            if (ic_kb < n_kb && ip_kb >= ic_kb - L.in0_slots + 1u &&
                cb_free(CB_IN08) >= (ic_kb - ip_kb + 1u) * q_tiles) {
                inc_w(cra(C_NOCX0 + 0u), c.nocy[c.y], S_I_RDY);
                ++ic_kb;
            }
            if (c.x == 0u && lead_unlocked < n_kb) {
                if (s_read(S_I_RDY) >= st.irdy + NCOL) {
                    st.irdy += NCOL;
                    const uint32_t y = c.nocy[c.y];
                    *s_ptr(S_I_GO) = fl + lead_unlocked;
                    mcast_flag(c.rowx0, y, c.rowx1, y, NCOL - 1u, 0, 0, 0, S_SRC_IG, S_I_GO, fl + lead_unlocked);
                    ++lead_unlocked;
                }
            }
        }
        if (wc < wpages && cb_free(wcb) >= (wc - wp + 1u) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1u) {
            cb_push_back(wcb, pt);
            ++wp;
        }
        if (s16_p < np && cb_free(CB_S16) >= n16) {
            read_s16_pair(o, p0 + s16_p, c.y);
            ++s16_p;
        }
        if (s32_p < total_s32 && cb_free(CB_S32) >= ct * sub_r) {
            read_s32_sub(o, p0 + (s32_p / n_sub), c.y, s32_p % n_sub);
            ++s32_p;
        }
    }
}

EVO_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), nr = o.nb;
    const uint32_t pages_kb = np * nq, pages = o.n_kb * pages_kb, pb = mm_page_bytes(o);
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(w_arena_arg(o)), base_off = mm_arena_off(o), g0 = mm_pair0(o, c.x) * nq;
    const uint32_t sub_bank_bytes = op_bank_bytes(o);
    const uint32_t s0 = A + L.stage, dst = A + L.w;
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[nr - 1];
    auto issue = [&](uint32_t j) {
        const uint32_t kb = j / pages_kb;
        const uint32_t jl = j % pages_kb;
        const uint32_t g = g0 + jl;
        const uint32_t off = base_off + kb * sub_bank_bytes;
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
    const bool is_proj = (o.what == W_PROJ_LN);
    const uint32_t ncg = is_proj ? NCG_P : NCG_V;
    const uint32_t stride = is_proj ? V_SHUF_K : V_D;
    const uint32_t w = stride / ncg;
    const uint32_t src_arg = is_proj ? C_SHUF_S : C_X_S;
    cb_point(CB_X32, A + L.x32, w, T16);
    const uint32_t r = c.lin / ncg, c0 = (c.lin % ncg) * w;
    cb_reserve_back(CB_X32, w);
    const uint32_t ax = get_write_ptr(CB_X32);
    for (uint32_t t = 0; t < w; ++t) {
        rdp(src_arg, T16, r * stride + c0 + t, ax + t * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X32, w);
    if (ncg > 1u) {
        cb_point(CB_R, A + L.r, 2 * ncg, T32);
        cb_reserve_back(CB_R, 2 * ncg);
        st.nr += ncg;
        wait_ge(S_NR, st.nr);
        cb_push_back(CB_R, 2 * ncg);
    }
}

EVO_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    uint32_t cam = 0, h = 0, g = 0;
    if (!vattn_core_info(c.x, c.y, c.lin, cam, h, g)) {
        return;
    }
    uint32_t r0 = 0, nr = 0;
    vattn_row_range(g, r0, nr);
    const uint32_t cam_row_off = cam * V_M;

    cb_point(CB_Q, A + L.q, nr * V_HD, T8);
    cb_point(CB_KV, A + L.kv, 2 * V_M * V_HD, T8);
    cb_reserve_back(CB_Q, nr * V_HD);
    cb_reserve_back(CB_KV, 2 * V_M * V_HD);
    const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(CB_KV);
    // Store K in [d][r] layout so Q @ K^T runs as ONE ct_dim=n block matmul (7x fewer Q unpacks + ROW_MOP!)
    // Store V in [r][d] layout after K so P @ V runs as ONE ct_dim=2 block matmul!
    for (uint32_t rr = 0; rr < nr; ++rr) {
        const uint32_t r = r0 + rr;
        const uint32_t gr = cam_row_off + r;
        for (uint32_t d = 0; d < V_HD; ++d) {
            rdp(C_QKV_S, T8, gr * V_NQKV + h * V_HD + d, aq + (rr * V_HD + d) * T8);
            rdp(C_QKV_S, T8, gr * V_NQKV + V_D + h * V_HD + d, akv + (d * V_M + r) * T8);
            rdp(C_QKV_S, T8, gr * V_NQKV + 2 * V_D + h * V_HD + d, akv + (V_HD * V_M + r * V_HD + d) * T8);
        }
    }
    noc_async_read_barrier();
    const uint32_t k0_off = r0 * T8;
    const uint32_t k1_off = (V_M + r0) * T8;
    const uint32_t v_off = (V_HD * V_M + r0 * V_HD) * T8;
    const uint32_t k_bytes = nr * T8;
    const uint32_t v_bytes = nr * V_HD * T8;
    for (uint32_t pg = 0; pg < V_ATT_G; ++pg) {
        if (pg == g) {
            continue;
        }
        uint32_t px = 0, py = 0;
        vattn_peer_xy(cam, h, pg, px, py);
        const uint32_t nx = cra(C_NOCX0 + px), ny = c.nocy[py];
        noc_async_write(akv + k0_off, get_noc_addr(nx, ny, akv + k0_off), k_bytes);
        noc_async_write(akv + k1_off, get_noc_addr(nx, ny, akv + k1_off), k_bytes);
        noc_async_write(akv + v_off, get_noc_addr(nx, ny, akv + v_off), v_bytes);
    }
    noc_async_writes_flushed();
    for (uint32_t pg = 0; pg < V_ATT_G; ++pg) {
        if (pg == g) {
            continue;
        }
        uint32_t px = 0, py = 0;
        vattn_peer_xy(cam, h, pg, px, py);
        inc_w(cra(C_NOCX0 + px), c.nocy[py], S_KVX);
    }
    st.kvx += V_ATT_G - 1u;
    wait_ge(S_KVX, st.kvx);
    cb_push_back(CB_Q, nr * V_HD);
    cb_push_back(CB_KV, 2 * V_M * V_HD);
}

// Double-buffered 2x2 pixel-shuffle (bf16 -> bf16) across ALL cameras!
EVO_OS void run_pshuf(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const auto out_acc = dram(C_SHUF_S, T16);
    const uint32_t sbuf[2] = {A + L.stage, A + L.stage + 3u * T16};
    const uint32_t dbuf[2] = {sbuf[0] + 2u * T16, sbuf[1] + 2u * T16};

    auto issue_read = [&](uint32_t it, uint32_t slot) {
        const uint32_t cam = it / (V_SHUF_M * V_SHUF_K);
        const uint32_t loc = it % (V_SHUF_M * V_SHUF_K);
        const uint32_t ro = loc / V_SHUF_K;
        const uint32_t col = loc % V_SHUF_K;
        const uint32_t blk = col / V_D;
        const uint32_t ct = col % V_D;
        const uint32_t dh = blk >> 1;
        const uint32_t cam_off = cam * V_M;
        noc_async_read_set_trid(1u + slot);
        rdp(C_X_S, T16, (cam_off + 4u * ro + dh) * V_D + ct, sbuf[slot]);
        rdp(C_X_S, T16, (cam_off + 4u * ro + 2u + dh) * V_D + ct, sbuf[slot] + T16);
    };

    uint32_t idx = 0;
    if (c.lin < o.items) {
        issue_read(c.lin, 0u);
    }
    for (uint32_t it = c.lin; it < o.items; it += NCORES, ++idx) {
        const uint32_t slot = idx & 1u;
        const uint32_t next_it = it + NCORES;
        if (next_it < o.items) {
            issue_read(next_it, slot ^ 1u);
        }
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + slot)) {
        }
        invalidate_l1_cache();

        const uint32_t loc = it % (V_SHUF_M * V_SHUF_K);
        const uint32_t col = loc % V_SHUF_K;
        const uint32_t dw = (col / V_D) & 1u;
        const uint32_t src_base = sbuf[slot];
        const uint32_t dst_addr = dbuf[slot];
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
        for (uint32_t r_out = 0; r_out < 32; ++r_out) {
            const uint32_t lh = r_out >> 4;
            const uint32_t ow = r_out & 15u;
            const uint32_t r_src = (ow << 1) + dw;
            volatile tt_l1_ptr uint32_t* src =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_base + lh * T16);
            // BF16 tile face layout: 128 uint32/face, 8 uint32/row
            const uint32_t sb = (r_src >> 4) * 256u + (r_src & 15u) * 8u;
            const uint32_t db = (r_out >> 4) * 256u + (r_out & 15u) * 8u;
            for (uint32_t w = 0; w < 8; ++w) {
                dst[db + w] = src[sb + w];
                dst[db + 128 + w] = src[sb + 128 + w];
            }
        }
        asm volatile("fence" ::: "memory");
        noc_async_write_page(it, out_acc, dst_addr);
    }
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
}

EVO_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP, arg0 = 0, arg1 = 0;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
        arg0 = L.in0_slots;
        arg1 = o.n_kb;
    } else if (o.kind == K_NORM && c.lin < o.items) {
        kind = K_NORM;
        const bool is_proj = (o.what == W_PROJ_LN);
        arg0 = is_proj ? NCG_P : NCG_V;
        arg1 = (is_proj ? V_SHUF_K : V_D) / arg0;
    } else if (o.kind == K_ATTN) {
        uint32_t cam = 0, h = 0, g = 0;
        if (vattn_core_info(c.x, c.y, c.lin, cam, h, g)) {
            uint32_t r0 = 0, nr = 0;
            vattn_row_range(g, r0, nr);
            kind = K_ATTN;
            arg0 = nr;
        }
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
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
    d[OD_ARG0] = arg0;
    d[OD_ARG1] = arg1;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.o16, L.o32, L.x32, L.scr, L.r,
                                L.q,   L.kv,  L.ss,  L.m,   L.op_, L.pm,  L.pl,  L.d,   L.part};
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
                    mm_receive(o, c, L, A, op, st);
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
            case K_SHUF:
                run_pshuf(o, c, L, A);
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
