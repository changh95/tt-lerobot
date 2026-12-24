// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (G05_VISION) NCRISC (NoC 0):
//   - Depth-4 trid weight feeders (y == WF_Y) + Mode-R compute receivers (bfp8 in0!) + side reads
//   - LayerNorm reads
//   - 2-way KV-exchange bfp8 FlashAttn ([d, t] K layout -> 2x less DRAM KV reads!)
//   - Double-buffered trid 2x2 Merger Repack (K_SHUF)
#include "api/dataflow/dataflow_api.h"
#include "gv_defs.hpp"

using namespace g05;
using namespace gv;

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

FORCE_INLINE bool has_resident_bias(uint32_t what) {
    return what == W_VQKV || what == W_VO || what == W_VFC1 || what == W_VFC2;
}
FORCE_INLINE uint32_t side16_n(const Op& o, uint32_t) {
    if (has_resident_bias(o.what)) {
        return 0u;
    }
    return (o.epi == E_POS) ? (2 * o.rpb) : 2u;
}
FORCE_INLINE uint32_t side32_n(const Op& o) { return (o.epi == E_RES_BIAS) ? (2 * o.rpb) : 0; }

G05_OS void read_side(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb;
    const uint32_t n16 = side16_n(o, p), n32 = side32_n(o);
    if (n16) {
        cb_reserve_back(CB_S16, n16);
        uint32_t a = get_write_ptr(CB_S16);
        if (o.epi == E_POS) {
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t r_cam = (r0 + r) % V_CAM_MT;
                rdp(C_POS, T16, r_cam * V_D + 2 * p + 0, a);
                rdp(C_POS, T16, r_cam * V_D + 2 * p + 1, a + T16);
                a += 2 * T16;
            }
        } else {
            const uint32_t arg = (o.what == W_MFC1) ? C_BMFC1 : C_BMFC2;
            rdp(arg, T16, 2 * p + 0, a);
            rdp(arg, T16, 2 * p + 1, a + T16);
        }
    }
    if (n32) {
        cb_reserve_back(CB_X16, n32);
        uint32_t a = get_write_ptr(CB_X16);
        for (uint32_t r = 0; r < rp; ++r) {
            rdp(C_X_S, T16, (r0 + r) * V_D + 2 * p + 0, a);
            rdp(C_X_S, T16, (r0 + r) * V_D + 2 * p + 1, a + T16);
            a += 2 * T16;
        }
    }
    noc_async_read_barrier();
    if (n16) {
        cb_push_back(CB_S16, n16);
    }
    if (n32) {
        cb_push_back(CB_X16, n32);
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
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    cb_point(icb, A + L.in0, nq * itiles, mm_itile(o));
    if (!has_resident_bias(o.what)) {
        cb_point(CB_S16, A + L.s16, 16, T16);
    }
    if (o.epi == E_RES_BIAS) {
        cb_point(CB_X16, A + L.s32, 4 * rp, T16);
    }
    const uint32_t fl = k << 16;
    uint32_t ip = 0, wc = 0, wp = 0, sp = (side16_n(o, 0) == 0 && side32_n(o) == 0) ? np : 0;

    // Issue initial weight credits immediately!
    while (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
        inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
        ++wc;
    }
    if (sp < np && o.epi != E_POS && o.epi != E_RES_BIAS && 2 * np <= 16) {
        cb_reserve_back(CB_S16, 2 * np);
        const uint32_t a = get_write_ptr(CB_S16);
        const uint32_t arg = (o.what == W_MFC1) ? C_BMFC1 : C_BMFC2;
        for (uint32_t s = 0; s < np; ++s) {
            const uint32_t p = p0 + s;
            rdp(arg, T16, 2 * p + 0, a + (2 * s + 0) * T16);
            rdp(arg, T16, 2 * p + 1, a + (2 * s + 1) * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_S16, 2 * np);
        sp = np;
    }

    while (ip < nq || wp < wpages || sp < np) {
        while (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
            cb_push_back(icb, itiles);
            ++ip;
        }
        while (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        while (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(wcb, pt);
            ++wp;
        }
        if (sp < np) {
            const uint32_t n16 = side16_n(o, p0 + sp), n32 = side32_n(o);
            if ((n16 == 0 || cb_free(CB_S16) >= n16) && (n32 == 0 || cb_free(CB_X16) >= n32)) {
                read_side(o, p0 + sp, r0);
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

// Column-staggered (x+j)&7 depth-4 trid weight feeder with 8-slot staging ring (issues next DRAM read BEFORE mcast!)
G05_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(
        (o.what == W_PATCH)  ? C_WPATCH
        : (o.what == W_MFC1) ? C_WMFC1
        : (o.what == W_MFC2) ? C_WMFC2
                             : (C_WB0 + o.layer));
    const uint32_t off = mm_arena_off(o);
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
            issue(j + W_DEPTH);  // overlap next DRAM read into disjoint slot (j+4)&7 DURING mcast!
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

G05_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    cb_point(CB_X16, A + L.x32, 8, T16);
    cb_point(CB_R, A + L.r, 2 * NCG_V, T32);
    const uint32_t r = c.lin / NCG_V, c0 = (c.lin % NCG_V) * 8;
    cb_reserve_back(CB_X16, 8);
    const uint32_t ax = get_write_ptr(CB_X16);
    for (uint32_t t = 0; t < 8; ++t) {
        rdp(C_X_S, T16, r * V_D + c0 + t, ax + t * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X16, 8);
    cb_reserve_back(CB_R, 2 * NCG_V);
    st.nr += NCG_V;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, 2 * NCG_V);
}

// 3-way (96-core) KV exchange bfp8 FlashAttn: each partner reads 2-3 K+V tiles & exchanges with peers!
G05_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    const uint32_t ch = c.lin / V_ATT_G, part = c.lin % V_ATT_G;
    uint32_t r0 = 0, nr = 0;
    v_attn_slice(part, r0, nr);
    const uint32_t base = ch * V_CAM_MT * V_HD;
    cb_point(CB_Q8, A + L.q, nr * V_HD, T8);
    cb_point(CB_KV8, A + L.kv, 2 * V_CAM_MT * V_HD, T8);
    cb_reserve_back(CB_Q8, nr * V_HD);
    cb_reserve_back(CB_KV8, 2 * V_CAM_MT * V_HD);
    const uint32_t aq = get_write_ptr(CB_Q8), akv = get_write_ptr(CB_KV8);
    for (uint32_t rr = 0; rr < nr; ++rr) {
        const uint32_t t = r0 + rr;
        for (uint32_t d = 0; d < V_HD; ++d) {
            rdp(C_Q_S, T8, base + t * V_HD + d, aq + (rr * V_HD + d) * T8);
            rdp(C_K_S, T8, base + t * V_HD + d, akv + (d * V_CAM_MT + t) * T8);
            rdp(C_V_S, T8, base + t * V_HD + d, akv + ((V_CAM_MT + t) * V_HD + d) * T8);
        }
    }
    noc_async_read_barrier();

    const uint32_t k0_off = (0 * V_CAM_MT + r0) * T8;
    const uint32_t k1_off = (1 * V_CAM_MT + r0) * T8;
    const uint32_t v_off = (V_CAM_MT + r0) * V_HD * T8;
    for (uint32_t p = 0; p < V_ATT_G; ++p) {
        if (p == part) {
            continue;
        }
        const uint32_t plin = ch * V_ATT_G + p;
        const uint32_t px = cra(C_NOCX0 + plin % NCOL), py = c.nocy[plin / NCOL];
        noc_async_write(akv + k0_off, get_noc_addr(px, py, akv + k0_off), nr * T8);
        noc_async_write(akv + k1_off, get_noc_addr(px, py, akv + k1_off), nr * T8);
        noc_async_write(akv + v_off, get_noc_addr(px, py, akv + v_off), nr * V_HD * T8);
    }
    noc_async_write_barrier();
    for (uint32_t p = 0; p < V_ATT_G; ++p) {
        if (p == part) {
            continue;
        }
        const uint32_t plin = ch * V_ATT_G + p;
        inc_w(cra(C_NOCX0 + plin % NCOL), c.nocy[plin / NCOL], S_KVX);
    }
    st.kvx += V_ATT_G - 1;
    wait_ge(S_KVX, st.kvx);

    cb_push_back(CB_Q8, nr * V_HD);
    cb_push_back(CB_KV8, 2 * V_CAM_MT * V_HD);
}

// Double-buffered trid 2x2 spatial merge repack: XN_S -> SHUF_S
G05_OS void run_shuf(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    if (c.lin >= o.items) {
        return;
    }
    const uint32_t src_base[2] = {A + L.stage, A + L.stage + 4 * T16};
    const uint32_t dst_base[2] = {A + L.stage + 8 * T16, A + L.stage + 9 * T16};
    const auto in_acc = dram(C_XN_S, T16);
    const auto out_acc = dram(C_SHUF_S, T16);
    auto issue = [&](uint32_t item, uint32_t slot) {
        const uint32_t mt = item / V_SHUF_K;
        const uint32_t d = (item % V_SHUF_K) % V_D;
        noc_async_read_set_trid(1 + slot);
        for (uint32_t k = 0; k < 4; ++k) {
            noc_async_read_page((4 * mt + k) * V_D + d, in_acc, src_base[slot] + k * T16);
        }
    };
    issue(c.lin, 0);
    uint32_t idx = 0;
    for (uint32_t item = c.lin; item < o.items; item += NCORES, ++idx) {
        const uint32_t slot = idx & 1u;
        const uint32_t next_item = item + NCORES;
        if (next_item < o.items) {
            issue(next_item, slot ^ 1u);
        }
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + slot)) {
        }
        invalidate_l1_cache();
        if (idx >= 2) {
            noc_async_writes_flushed();
        }
        const uint32_t col = item % V_SHUF_K;
        const uint32_t q = col / V_D;
        const uint32_t base = src_base[slot];
        const uint32_t out_l1 = dst_base[slot];
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t si = 4 * r + q;
            const uint32_t st = si >> 5;
            const uint32_t sr = si & 31u;
            const uint32_t sb = ((sr >> 4) * 2 * 256 + (sr & 15u) * 16) * 2;
            const uint32_t db = ((r >> 4) * 2 * 256 + (r & 15u) * 16) * 2;
            for (uint32_t fc = 0; fc < 2; ++fc) {
                volatile tt_l1_ptr uint32_t* s =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + st * T16 + sb + fc * 512);
                volatile tt_l1_ptr uint32_t* d_ptr =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1 + db + fc * 512);
                for (uint32_t w = 0; w < 8; ++w) {
                    d_ptr[w] = s[w];
                }
            }
        }
        asm volatile("fence" ::: "memory");
        noc_async_write_page(item, out_acc, out_l1);
    }
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
}

G05_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_NORM || o.kind == K_ATTN) {
        kind = (c.lin < o.items) ? o.kind : K_NOP;
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
    d[OD_LAYER] = o.layer;
    uint32_t rpb_val = o.rpb;
    if (o.kind == K_ATTN && c.lin < o.items) {
        uint32_t r0_dummy = 0;
        v_attn_slice(c.lin % V_ATT_G, r0_dummy, rpb_val);
    }
    d[OD_RPB] = rpb_val;
    d[OD_KT] = o.kt;
    d[OD_PIECE] = o.piece;
    if (o.kind == K_MM) {
        d[OD_NP] = mm_pairs(o, c.x);
        d[OD_P0] = mm_pair0(o, c.x);
    }
    d[OD_EPI] = o.epi;
    d[OD_WBF16] = o.wbf16;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_IN08] = o.in0_8;
    d[OD_OUT8] = o.out_8;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.o16, L.o32, L.o8, L.x32,
                                L.scr, L.r,   L.q,   L.kv,  L.ss,  L.m,   L.pl};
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
    cb_reserve_back(CB_CONST, CST_BASIC_N);
    for (uint32_t i = 0; i < CST_BASIC_N; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }
    // Load boot-resident 2D axial RoPE tables ONCE into CB_ROPE + compact 24L biases into CB_BIAS!
    cb_reserve_back(CB_ROPE, 4 * NUM_CAMS);
    const uint32_t arope = get_write_ptr(CB_ROPE);
    const uint32_t r0_boot = (c.y < 8) ? (c.y * NUM_CAMS) : 0u;
    for (uint32_t r = 0; r < NUM_CAMS; ++r) {
        const uint32_t r_cam = (r0_boot + r) % V_CAM_MT;
        rdp(C_COS, T16, r_cam * 2 + 0, arope + (4 * r + 0) * T16);
        rdp(C_SIN, T16, r_cam * 2 + 0, arope + (4 * r + 1) * T16);
        rdp(C_COS, T16, r_cam * 2 + 1, arope + (4 * r + 2) * T16);
        rdp(C_SIN, T16, r_cam * 2 + 1, arope + (4 * r + 3) * T16);
    }
    cb_reserve_back(CB_BIAS, V_BIAS_TILES);
    if (c.y < 8) {
        const uint32_t ab = get_write_ptr(CB_BIAS);
        for (uint32_t i = 0; i < V_BIAS_TILES; ++i) {
            rdp(C_VVEC, T16, c.x * V_BIAS_TILES + i, ab + i * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_BASIC_N);
    cb_push_back(CB_ROPE, 4 * NUM_CAMS);
    cb_push_back(CB_BIAS, V_BIAS_TILES);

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
                if (c.lin < o.items) {
                    attn_read(o, c, L, A, st);
                }
                break;
            case K_SHUF: run_shuf(o, c, L, A); break;
            default: break;
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        *s_ptr(S_NCDONE) = op + 1;
        wait_ge(S_GO, op + 1);
    }
    noc_async_full_barrier();
}
