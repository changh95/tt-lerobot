// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (NAT_VISION) NCRISC (NoC 0):
//   - Column-staggered depth-4 trid 8-bank weight feeders (y == WF_Y)
//   - Mode-R compute receivers + side tiles (pos / bias / fp32 residual)
//   - LayerNorm (768, affine PostLN, & 3072 Projector LN)
//   - Single-pass 96-core 2-slot FlashAttention KV multicast
//   - Double-buffered trid 2x2 pixel-unshuffle (16x16 -> 8x8, 768 -> 3072)
#include "api/dataflow/dataflow_api.h"
#include "nv_defs.hpp"

using namespace nat;
using namespace nv;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
NAT_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

FORCE_INLINE uint32_t w_arena_arg(const Op& o) {
    if (o.what == W_PATCH) {
        return C_WPATCH;
    }
    if (o.what == W_PROJ1 || o.what == W_PROJ2) {
        return C_WPROJ;
    }
    return C_WS0 + o.layer;
}

FORCE_INLINE uint32_t bias_page(const Op& o, uint32_t col) {
    switch (o.what) {
        case W_SQKV: return o.layer * SV_N + SV_BQKV + col;
        case W_SO: return o.layer * SV_N + SV_BO + col;
        case W_SFC1: return o.layer * SV_N + SV_BFC1 + col;
        case W_SFC2: return o.layer * SV_N + SV_BFC2 + col;
        default: return col;
    }
}

NAT_OS void read_side(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb;
    const uint32_t n16 = (o.epi == E_POS) ? (2 * rp) : 2u;
    const uint32_t n32 = (o.epi == E_RES_BIAS) ? (2 * rp) : 0u;
    cb_reserve_back(CB_S16, n16);
    uint32_t a16 = get_write_ptr(CB_S16);
    if (o.epi == E_POS) {
        for (uint32_t r = 0; r < rp; ++r) {
            const uint32_t pos_row = (r0 + r) % S_M;
            rdp(C_POS, T16, pos_row * S_D + 2 * p + 0, a16);
            rdp(C_POS, T16, pos_row * S_D + 2 * p + 1, a16 + T16);
            a16 += 2 * T16;
        }
    } else {
        const uint32_t ba = (o.what == W_PROJ1) ? C_BPROJ1 : (o.what == W_PROJ2 ? C_BPROJ2 : C_SVEC);
        rdp(ba, T16, bias_page(o, 2 * p + 0), a16);
        rdp(ba, T16, bias_page(o, 2 * p + 1), a16 + T16);
    }
    if (n32) {
        cb_reserve_back(CB_S32, n32);
        uint32_t a32 = get_write_ptr(CB_S32);
        for (uint32_t r = 0; r < rp; ++r) {
            rdp(C_X_S, T32, (r0 + r) * S_D + 2 * p + 0, a32);
            rdp(C_X_S, T32, (r0 + r) * S_D + 2 * p + 1, a32 + T32);
            a32 += 2 * T32;
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_S16, n16);
    if (n32) {
        cb_push_back(CB_S32, n32);
    }
}

NAT_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, r0 = c.y * rp, nq = mm_nq(o), p0 = mm_pair0(o, c.x);
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq, itiles = rp * o.piece;
    const uint32_t n16 = (o.epi == E_POS) ? (2 * rp) : 2u;
    const uint32_t n32 = (o.epi == E_RES_BIAS) ? (2 * rp) : 0u;
    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    cb_point(icb, A + L.in0, nq * itiles, mm_itile(o));
    cb_point(CB_S16, A + L.s16, (o.epi == E_POS) ? (4 * rp) : 4u, T16);
    if (n32) {
        cb_point(CB_S32, A + L.s32, 4 * rp, T32);
    }
    const uint32_t fl = k << 16;
    uint32_t ip = 0, wc = 0, wp = 0, sp = 0;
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
        if (sp < np && cb_free(CB_S16) >= n16 && (n32 == 0 || cb_free(CB_S32) >= n32)) {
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
    const uint32_t warena = cra(w_arena_arg(o)), off = mm_arena_off(o);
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

NAT_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    const bool is_proj = (o.what == W_PROJ_LN);
    const bool is_aff = (o.what == W_POSTLN);
    const uint32_t ncg = o.ncg;
    const uint32_t nnorm = is_proj ? NNORM_P : NNORM_S;
    if (c.lin >= nnorm || c.lin >= o.items) {
        return;
    }
    const uint32_t r = c.lin / ncg, grp = c.lin % ncg, c0 = grp * 8;
    const uint32_t d_tiles = is_proj ? S_SHUF_K : S_D;
    cb_point(CB_R, A + L.r, 2 * ncg, T32);
    if (is_proj) {
        cb_point(CB_Q, A + L.q, 8, T16);
        cb_reserve_back(CB_Q, 8);
        const uint32_t ax = get_write_ptr(CB_Q);
        for (uint32_t t = 0; t < 8; ++t) {
            rdp(C_SHUF_S, T16, r * d_tiles + c0 + t, ax + t * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, 8);
    } else {
        cb_point(CB_X32, A + L.x32, 8, T32);
        cb_reserve_back(CB_X32, 8);
        const uint32_t ax = get_write_ptr(CB_X32);
        for (uint32_t t = 0; t < 8; ++t) {
            rdp(C_X_S, T32, r * d_tiles + c0 + t, ax + t * T32);
        }
        if (is_aff) {
            cb_point(CB_S16, A + L.s16, 16, T16);
            cb_reserve_back(CB_S16, 16);
            const uint32_t as = get_write_ptr(CB_S16);
            for (uint32_t t = 0; t < 8; ++t) {
                rdp(C_POSTLN, T16, c0 + t, as + t * T16);
                rdp(C_POSTLN, T16, S_D + c0 + t, as + (8 + t) * T16);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_X32, 8);
        if (is_aff) {
            cb_push_back(CB_S16, 16);
        }
    }
    cb_reserve_back(CB_R, 2 * ncg);
    st.nr0 += ncg;
    wait_ge(S_NR0, st.nr0);
    cb_push_back(CB_R, 2 * ncg);
}

NAT_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t bat_cams, NState& st) {
    uint32_t h = 0, g = 0;
    if (!s_attn_map(c.x, c.y, h, g)) {
        return;
    }
    constexpr uint32_t KV_SLOT_T = 2 * S_M * S_HD;  // 32 tiles (16 K + 16 V)
    cb_point(CB_Q, A + L.q, 2 * S_HD, T16);
    cb_point(CB_KV, A + L.kv, 2 * KV_SLOT_T, T16);
    const uint32_t mx0 = (h < 10) ? cra(C_NOCX0 + 0) : c.colx;
    const uint32_t mx1 = (h < 10) ? cra(C_NOCX0 + 7) : c.colx;
    const uint32_t my0 = (h < 10) ? c.nocy[h] : c.nocy[0];
    const uint32_t my1 = (h < 10) ? c.nocy[h] : c.nocy[7];

    for (uint32_t bc = 0; bc < bat_cams; ++bc) {
        const uint32_t r = bc * S_M + g;
        cb_reserve_back(CB_Q, S_HD);
        cb_reserve_back(CB_KV, KV_SLOT_T);
        const uint32_t aq = get_write_ptr(CB_Q);
        const uint32_t akv = get_write_ptr(CB_KV);
        const uint32_t my_k = akv + g * S_HD * T16;
        const uint32_t my_v = akv + (S_M + g) * S_HD * T16;
        for (uint32_t d = 0; d < S_HD; ++d) {
            rdp(C_QKV_S, T16, r * S_NQKV + h * S_HD + d, aq + d * T16);
            rdp(C_QKV_S, T16, r * S_NQKV + S_D + h * S_HD + d, my_k + d * T16);
            rdp(C_QKV_S, T16, r * S_NQKV + 2 * S_D + h * S_HD + d, my_v + d * T16);
        }
        noc_async_read_barrier();
        // Multicast this core's 2 K tiles and 2 V tiles across the 8-core 1D head rectangle
        noc_async_write_multicast(my_k, mcast_addr(mx0, my0, mx1, my1, my_k), S_HD * T16, 7, false);
        noc_async_write_multicast(my_v, mcast_addr(mx0, my0, mx1, my1, my_v), S_HD * T16, 7, false);
        noc_async_write_barrier();
        for (uint32_t pg = 0; pg < 8; ++pg) {
            if (pg != g) {
                const uint32_t px = (h < 10) ? cra(C_NOCX0 + pg) : c.colx;
                const uint32_t py = (h < 10) ? c.nocy[h] : c.nocy[pg];
                inc_w(px, py, S_KVX);
            }
        }
        st.kvx += 7;
        wait_ge(S_KVX, st.kvx);
        cb_push_back(CB_Q, S_HD);
        cb_push_back(CB_KV, KV_SLOT_T);
    }
}

// Double-buffered trid 2x2 pixel-unshuffle: XN_S [BAT*8, 24] -> SHUF_S [BAT*2, 96]
NAT_OS void run_pshuf(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    if (c.lin >= o.items) {
        return;
    }
    const uint32_t src_base[2] = {A + L.stage, A + L.stage + 4 * T16};
    const uint32_t dst_base[2] = {A + L.stage + 8 * T16, A + L.stage + 9 * T16};
    const auto in_acc = dram(C_XN_S, T16);
    const auto out_acc = dram(C_SHUF_S, T16);
    auto issue = [&](uint32_t it, uint32_t slot) {
        const uint32_t ro = it / S_SHUF_K;
        const uint32_t col = it % S_SHUF_K;
        const uint32_t ct = col % S_D;
        const uint32_t bc = ro / S_SHUF_M;
        const uint32_t ro_cam = ro % S_SHUF_M;
        noc_async_read_set_trid(1 + slot);
        for (uint32_t lh = 0; lh < 4; ++lh) {
            const uint32_t sr = bc * S_M + ro_cam * 4 + lh;
            noc_async_read_page(sr * S_D + ct, in_acc, src_base[slot] + lh * T16);
        }
    };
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
        const uint32_t blk = col / S_D;
        const uint32_t dh = blk >> 1;
        const uint32_t dw = blk & 1u;
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base[slot]);
        for (uint32_t r_out = 0; r_out < 32; ++r_out) {
            const uint32_t lh = r_out >> 3;
            const uint32_t w_out = r_out & 7u;
            const uint32_t r_src = (dh << 4) + (w_out << 1) + dw;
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

NAT_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t bat_cams) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    uint32_t nitems = 0;
    uint32_t arg0 = 0;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_NORM) {
        const uint32_t nnorm = (o.what == W_PROJ_LN) ? NNORM_P : NNORM_S;
        if (c.lin < nnorm && c.lin < o.items) {
            kind = K_NORM;
            nitems = 1;
            arg0 = o.ncg;
        }
    } else if (o.kind == K_ATTN) {
        uint32_t ah = 0, ag = 0;
        if (s_attn_map(c.x, c.y, ah, ag)) {
            kind = K_ATTN;
            nitems = bat_cams;
            arg0 = bat_cams;
        }
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
    d[OD_RPB] = o.rpb;
    d[OD_KT] = o.kt;
    d[OD_PIECE] = o.piece;
    d[OD_NP] = mm_pairs(o, c.x);
    d[OD_NITEMS] = nitems;
    d[OD_EPI] = o.epi;
    d[OD_WBF16] = o.wbf16;
    d[OD_IN08] = o.in0_8;
    d[OD_OUT8] = o.out_8;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_ARG0] = arg0;
    if (kind != K_NOP) {
        d[OD_A + OA_IN0] = A + L.in0;
        d[OD_A + OA_W] = A + L.w;
        d[OD_A + OA_S16] = A + L.s16;
        d[OD_A + OA_S32] = A + L.s32;
        d[OD_A + OA_X32] = A + L.x32;
        d[OD_A + OA_R] = A + L.r;
        d[OD_A + OA_Q] = A + L.q;
        d[OD_A + OA_KV] = A + L.kv;
        d[OD_A + OA_O16] = A + L.o16;
        d[OD_A + OA_O32] = A + L.o32;
        d[OD_A + OA_O8] = A + L.o8;
        d[OD_A + OA_SCR] = A + L.scr;
        d[OD_A + OA_SS] = A + L.ss;
        d[OD_A + OA_M] = A + L.m;
        d[OD_A + OA_PL] = A + L.pl;
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(CB_OPD, 1);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
    constexpr uint32_t BAT_CAMS = (NUM_CAMS == 2) ? 2u : 1u;
    constexpr uint32_t N_GROUPS = NUM_CAMS / BAT_CAMS;
    constexpr uint32_t ARENA = get_compile_time_arg_val(CT_ARENA);

    Core c{};
    load_core(c);
    const uint32_t A = cbase(CB_ARENA);

    // Load constant tiles once into CB_CONST
    cb_reserve_back(CB_CONST, CST_BASIC_N);
    const uint32_t ca = get_write_ptr(CB_CONST);
    for (uint32_t i = 0; i < CST_BASIC_N; ++i) {
        rdp(C_CONST, T16, i, ca + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_BASIC_N);

    // Wait for BRISC boot barrier (sem 1)
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    NState st{};
    uint32_t k = 0;
    for (uint32_t grp = 0; grp < N_GROUPS; ++grp) {
        for (uint32_t op = 0; op < N_OPS_GRP; ++op, ++k) {
            const Op o = make_op(op, BAT_CAMS);
            const Lay L = layout_op(o, ARENA);
            share_oplay(o, L, k);
            push_opd(o, L, c, A, BAT_CAMS);
            switch (o.kind) {
                case K_MM:
                    if (c.y == WF_Y) {
                        feed_w(o, c, L, A, k, st);
                    } else if (c.y < o.nb) {
                        mm_receive(o, c, L, A, k);
                    }
                    break;
                case K_NORM: norm_read(o, c, L, A, st); break;
                case K_ATTN: attn_read(o, c, L, A, BAT_CAMS, st); break;
                case K_SHUF: run_pshuf(o, c, L, A); break;
                default: break;
            }
            noc_async_full_barrier();
            *s_ptr(S_NCDONE) = k + 1;
            wait_ge(S_GO, k + 1);
        }
    }
    noc_async_full_barrier();
}
