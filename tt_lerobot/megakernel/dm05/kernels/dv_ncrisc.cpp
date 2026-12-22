// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (DM05_VISION) NCRISC (NoC 0):
//   - Weight feeders (x, WF_Y): double-buffered 8-bank striped DRAM reads -> column multicast
//   - Compute cores: in0/weight receivers + side tiles (pos / bias / fp32 residual)
//   - Norm (LayerNorm / PostLN / mm_soft_emb_norm RMSNorm) reads
//   - Attention: reads Q (8 row tiles), 1D 4-core multicast K/V per head (16 heads x 4 groups = 64 cores)
//   - 2x2 AvgPool reads (4 input tiles per output tile)
//   - Untilize [256, 2560] TILE -> ROW_MAJOR directly in L1
#include "api/dataflow/dataflow_api.h"
#include "dv_defs.hpp"

using namespace dm05;
using namespace dv;

namespace {

constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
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

DM_OS void load_core(Core& c) {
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
    if (o.what == W_PROJ) {
        return C_WPROJ;
    }
    return C_WS0 + o.layer;
}

FORCE_INLINE uint32_t bias_page(const Op& o, uint32_t col) {
    switch (o.what) {
        case W_SQKV: return o.layer * SV_N + SV_BQKV + col;
        case W_SO: return o.layer * SV_N + SV_BO + col;
        case W_SFC1: return o.layer * SV_N + SV_BFC1 + col;
        default: return o.layer * SV_N + SV_BFC2 + col;  // W_SFC2
    }
}

DM_OS void read_side(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb;
    const uint32_t n16 = (o.epi == E_POS) ? 2 * rp : (o.epi == E_NONE ? 0 : 2);
    const uint32_t n32 = (o.epi == E_RES_BIAS) ? 2 * rp : 0;
    if (n16) {
        cb_reserve_back(CB_S16, n16);
        uint32_t a16 = get_write_ptr(CB_S16);
        if (o.epi == E_POS) {
            for (uint32_t r = 0; r < rp; ++r) {
                rdp(C_POS, T16, (r0 + r) * S_D + 2 * p + 0, a16);
                rdp(C_POS, T16, (r0 + r) * S_D + 2 * p + 1, a16 + T16);
                a16 += 2 * T16;
            }
        } else {
            rdp(C_SVEC, T16, bias_page(o, 2 * p + 0), a16);
            rdp(C_SVEC, T16, bias_page(o, 2 * p + 1), a16 + T16);
        }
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
    if (n16) {
        cb_push_back(CB_S16, n16);
    }
    if (n32) {
        cb_push_back(CB_S32, n32);
    }
}

DM_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t rp = o.rpb, r0 = c.y * rp, nq = mm_nq(o);
    const uint32_t np = mm_pairs(o, c.x), p0 = mm_pair0(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq;
    const uint32_t itiles = rp * o.piece;
    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    cb_point(CB_IN0, A + L.in0, (o.mode == MM_S ? IN0_SLOTS : nq) * itiles, T16);
    if (o.epi != E_NONE) {
        cb_point(CB_S16, A + L.s16, 16, T16);
    }
    if (o.epi == E_RES_BIAS) {
        cb_point(CB_S32, A + L.s32, 4 * rp, T32);
    }
    const uint32_t fl = k << 16;
    const uint32_t spairs = (o.epi == E_NONE) ? 0 : np;
    const uint32_t n16 = (o.epi == E_POS) ? 2 * rp : (o.epi == E_NONE ? 0 : 2);
    const uint32_t n32 = (o.epi == E_RES_BIAS) ? 2 * rp : 0;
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
        if (sp < spairs && (n16 == 0 || cb_free(CB_S16) >= n16) && (n32 == 0 || cb_free(CB_S32) >= n32)) {
            read_side(o, p0 + sp, r0);
            ++sp;
        }
    }
}

struct NState {
    uint32_t wbase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr = 0;
    uint32_t kvx = 0;
};

DM_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(w_arena_arg(o)), off = mm_arena_off(o), p0 = mm_pair0(o, c.x);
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

DM_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    const bool is_rms = (o.kind == K_RMS);
    const uint32_t x_arg = is_rms ? C_POOL_S : C_X_S;
    const uint32_t n_stat = is_rms ? NCG_S : (2 * NCG_S);
    cb_point(CB_X32, A + L.x32, S_NORM_K, T32);
    cb_point(CB_R, A + L.r, n_stat, T32);
    const uint32_t r = c.lin / NCG_S, grp = c.lin % NCG_S, c0 = grp * S_NORM_K;
    cb_reserve_back(CB_X32, S_NORM_K);
    const uint32_t ax = get_write_ptr(CB_X32);
    for (uint32_t t = 0; t < S_NORM_K; ++t) {
        rdp(x_arg, T32, r * S_D + c0 + t, ax + t * T32);
    }
    if (o.what == W_POSTLN) {
        cb_point(CB_S16, A + L.s16, 2 * S_NORM_K, T16);
        cb_reserve_back(CB_S16, 2 * S_NORM_K);
        const uint32_t as = get_write_ptr(CB_S16);
        for (uint32_t t = 0; t < S_NORM_K; ++t) {
            rdp(C_POSTLN, T16, c0 + t, as + t * T16);
            rdp(C_POSTLN, T16, S_D + c0 + t, as + (S_NORM_K + t) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_X32, S_NORM_K);
    if (o.what == W_POSTLN) {
        cb_push_back(CB_S16, 2 * S_NORM_K);
    }
    cb_reserve_back(CB_R, n_stat);
    st.nr += NCG_S;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, n_stat);
}

DM_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    uint32_t h = 0, g = 0;
    if (!s_attn_map(c.x, c.y, h, g)) {
        return;
    }
    cb_point(CB_Q, A + L.q, 8 * S_HD, T16);
    cb_point(CB_KV, A + L.kv, 2 * S_M * S_HD, T16);
    const uint32_t r0 = g * 8;
    cb_reserve_back(CB_Q, 8 * S_HD);
    cb_reserve_back(CB_KV, 2 * S_M * S_HD);
    const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(CB_KV);
    for (uint32_t rr = 0; rr < 8; ++rr) {
        const uint32_t r = r0 + rr;
        for (uint32_t d = 0; d < S_HD; ++d) {
            rdp(C_QKV_S, T16, r * S_NQKV + h * S_HD + d, aq + (rr * S_HD + d) * T16);
            rdp(C_QKV_S, T16, r * S_NQKV + S_DCTX + h * S_HD + d, akv + (r * S_HD + d) * T16);
            rdp(C_QKV_S, T16, r * S_NQKV + 2 * S_DCTX + h * S_HD + d, akv + ((S_M + r) * S_HD + d) * T16);
        }
    }
    noc_async_read_barrier();
    // 1D 4-core row multicast of K (48 KB) & V (48 KB) along head h's rectangle!
    const uint32_t k_off = r0 * S_HD * T16;
    const uint32_t v_off = (S_M + r0) * S_HD * T16;
    const uint32_t chunk_bytes = 8 * S_HD * T16;
    const uint32_t x_base = (h < 8) ? 0 : 4;
    const uint32_t x0 = cra(C_NOCX0 + x_base);
    const uint32_t x1 = cra(C_NOCX0 + x_base + 3);
    const uint32_t y0 = c.nocy[h & 7u];
    noc_async_write_multicast(akv + k_off, mcast_addr(x0, y0, x1, y0, akv + k_off), chunk_bytes, 3, false);
    noc_async_write_multicast(akv + v_off, mcast_addr(x0, y0, x1, y0, akv + v_off), chunk_bytes, 3, false);
    noc_async_write_barrier();
    for (uint32_t pg = 0; pg < S_ATT_G; ++pg) {
        if (pg != g) {
            inc_w(cra(C_NOCX0 + x_base + pg), y0, S_KVX);
        }
    }
    st.kvx += S_ATT_G - 1;
    wait_ge(S_KVX, st.kvx);
    cb_push_back(CB_Q, 8 * S_HD);
    cb_push_back(CB_KV, 2 * S_M * S_HD);
}

DM_OS void pool_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_IN0, A + L.in0, 4, T16);
    for (uint32_t it = c.lin; it < o.items; it += NCORES) {
        const uint32_t ro = it / S_D;
        const uint32_t ct = it % S_D;
        cb_reserve_back(CB_IN0, 4);
        const uint32_t dst = get_write_ptr(CB_IN0);
        for (uint32_t j = 0; j < 4; ++j) {
            rdp(C_XN_S, T16, (4 * ro + j) * S_D + ct, dst + j * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_IN0, 4);
    }
}

// Untilize IMG_TILE [8, 80] bf16 -> IMG_RM [NUM_CAMS * 256, 2560] bf16 ROW_MAJOR (page size = 5120 B)
DM_OS void run_untilize(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t cam) {
    if (c.lin >= o.items) {
        return;
    }
    const uint32_t rt = c.lin / 4;
    const uint32_t grp = c.lin % 4;
    const uint32_t tile_base = A + L.stage;
    const uint32_t rm_base = tile_base + 20 * T16;
    for (uint32_t t = 0; t < 20; ++t) {
        rdp(C_IMG_TILE, T16, rt * V_D + grp * 20 + t, tile_base + t * T16);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    // Untile 20 bf16 tiles [32, 640] into 32 contiguous row-major rows of 1280 bytes each
    for (uint32_t r = 0; r < 32; ++r) {
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm_base + r * 1280);
        for (uint32_t t = 0; t < 20; ++t) {
            const uint32_t t_addr = tile_base + t * T16;
            for (uint32_t h = 0; h < 2; ++h) {
                volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    t_addr + (((r >> 4) * 2 + h) * 256 + (r & 15) * 16) * 2);
                const uint32_t d0 = (t * 32 + h * 16) / 2;
                for (uint32_t w = 0; w < 8; ++w) {
                    dst[d0 + w] = src[w];
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");

    const auto out_rm = dram(C_IMG_RM, 2560 * 2);
    const uint32_t row0 = cam * 256 + rt * 32;
    for (uint32_t r = 0; r < 32; ++r) {
        noc_async_write(rm_base + r * 1280, out_rm.get_noc_addr(row0 + r, grp * 1280), 1280);
    }
    noc_async_write_barrier();
}

DM_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    uint32_t nitems = 0;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if ((o.kind == K_NORM || o.kind == K_RMS) && c.lin < o.items) {
        kind = o.kind;
    } else if (o.kind == K_ATTN) {
        uint32_t ah = 0, ag = 0;
        if (s_attn_map(c.x, c.y, ah, ag)) {
            kind = K_ATTN;
        }
    } else if (o.kind == K_POOL && c.lin < o.items) {
        kind = K_POOL;
        nitems = (o.items - c.lin + NCORES - 1) / NCORES;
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
    d[OD_NITEMS] = nitems;
    const uint32_t off[OA_N] = {L.in0, L.w, L.s16, L.s32, L.part, L.o16, L.o32, L.x32, L.scr,
                                L.r,   L.q, L.kv,  L.ss,  L.m,    L.op_, L.pm,  L.pl,  L.d};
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
    for (uint32_t cam = 0; cam < NUM_CAMS; ++cam) {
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
                case K_RMS:
                    if (c.lin < o.items) {
                        norm_read(o, c, L, A, st);
                    }
                    break;
                case K_ATTN:
                    attn_read(o, c, L, A, st);
                    break;
                case K_POOL:
                    if (c.lin < o.items) {
                        pool_read(o, c, L, A);
                    }
                    break;
                case K_UNTIL:
                    run_untilize(o, c, L, A, cam);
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
