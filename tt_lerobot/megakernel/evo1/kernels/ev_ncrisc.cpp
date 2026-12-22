// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (EVO_VISION) NCRISC (NoC 0):
//   - Weight feeders (x, WF_Y=9): double-buffered 8-bank striped DRAM reads -> column multicast (y = 0..nb-1)
//   - Compute cores: in0/weight receivers + side tiles (pos / bias / fp32 residual)
//   - LayerNorm (Vision 1024 & Projector 4096): reads 16 fp32 tiles + waits for peer stats
//   - Attention (16 heads x 6 groups = 96 cores): reads <=6 Q tiles, peer-exchanges K/V across 6 peers
//   - 2x2 Pixel-shuffle (fp32 -> fp32): rows 0..1023 (tiles 0..31) -> 256 tokens x 4096 (8 x 128 tiles)
#include "api/dataflow/dataflow_api.h"
#include "ev_defs.hpp"

using namespace evo;
using namespace ev;

namespace {

constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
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
        case W_VFC2A: return o.layer * VV_N + VV_BFC2 + col;
        default: return col;  // W_PROJ1 / W_PROJ2
    }
}

EVO_OS void read_side(const Op& o, uint32_t p, uint32_t r0) {
    const uint32_t rp = o.rpb;
    const uint32_t n16 = (o.epi == E_RES) ? 0 : ((o.epi == E_POS) ? 2 * rp : 2);
    const uint32_t n32 = (o.epi == E_RES_BIAS || o.epi == E_RES) ? 2 * rp : 0;
    if (n16) {
        cb_reserve_back(CB_S16, n16);
        uint32_t a16 = get_write_ptr(CB_S16);
        if (o.epi == E_POS) {
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t row = (r0 + r < V_M) ? (r0 + r) : (V_M - 1);
                rdp(C_POS, T16, row * V_D + 2 * p + 0, a16);
                rdp(C_POS, T16, row * V_D + 2 * p + 1, a16 + T16);
                a16 += 2 * T16;
            }
        } else {
            const uint32_t ba = (o.what == W_PROJ1) ? C_BPROJ1 : ((o.what == W_PROJ2) ? C_BPROJ2 : C_VVEC);
            rdp(ba, T16, bias_page(o, 2 * p + 0), a16);
            rdp(ba, T16, bias_page(o, 2 * p + 1), a16 + T16);
        }
    }
    if (n32) {
        cb_reserve_back(CB_S32, n32);
        uint32_t a32 = get_write_ptr(CB_S32);
        for (uint32_t r = 0; r < rp; ++r) {
            const uint32_t row = (r0 + r < V_M) ? (r0 + r) : (V_M - 1);
            rdp(C_X_S, T32, row * V_D + 2 * p + 0, a32);
            rdp(C_X_S, T32, row * V_D + 2 * p + 1, a32 + T32);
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

EVO_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, r0 = c.y * rp, nq = mm_nq(o), p0 = mm_pair0(o, c.x);
    const uint32_t wcb = o.wbf16 ? CB_W16 : CB_W8;
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq, itiles = rp * o.piece;
    cb_point(wcb, A + L.w, L.w_slots * pt, mm_wtile(o));
    cb_point(CB_IN0, A + L.in0, nq * itiles, T16);
    const uint32_t n16 = (o.epi == E_RES) ? 0 : ((o.epi == E_POS) ? 2 * rp : 2);
    const uint32_t n32 = (o.epi == E_RES_BIAS || o.epi == E_RES) ? 2 * rp : 0;
    if (n16) {
        cb_point(CB_S16, A + L.s16, 16, T16);
    }
    if (n32) {
        cb_point(CB_S32, A + L.s32, 4 * rp, T32);
    }
    const uint32_t fl = k << 16;
    uint32_t ip = 0, wc = 0, wp = 0, sp = 0;
    while (ip < nq || wp < wpages || sp < np) {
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
        if (sp < np && (n16 == 0 || cb_free(CB_S16) >= n16) && (n32 == 0 || cb_free(CB_S32) >= n32)) {
            read_side(o, p0 + sp, r0);
            ++sp;
        }
    }
}

struct NState {
    uint32_t wbase[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr = 0;
    uint32_t kvx = 0;
};

EVO_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(w_arena_arg(o)), off = mm_arena_off(o), g0 = mm_pair0(o, c.x) * nq;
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

EVO_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    const bool is_proj = (o.what == W_PROJ_LN);
    const uint32_t ncg = is_proj ? NCG_P : NCG_V;
    const uint32_t src_arg = is_proj ? C_SHUF_S : C_X_S;
    const uint32_t stride = is_proj ? V_SHUF_K : V_D;
    cb_point(CB_X32, A + L.x32, 16, T32);
    cb_point(CB_R, A + L.r, 2 * ncg, T32);
    const uint32_t r = c.lin / ncg, c0 = (c.lin % ncg) * 16;
    cb_reserve_back(CB_X32, 16);
    const uint32_t ax = get_write_ptr(CB_X32);
    for (uint32_t t = 0; t < 16; ++t) {
        rdp(src_arg, T32, r * stride + c0 + t, ax + t * T32);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X32, 16);
    cb_reserve_back(CB_R, 2 * ncg);
    st.nr += ncg;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, 2 * ncg);
}

EVO_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    const uint32_t h = c.lin / V_ATT_G, g = c.lin % V_ATT_G;
    const uint32_t r0 = g * 6;
    const uint32_t nr = (g < 5) ? 6 : 3;  // 5*6 + 3 = 33 row tiles!
    cb_point(CB_Q, A + L.q, nr * V_HD, T16);
    cb_point(CB_KV, A + L.kv, 2 * V_M * V_HD, T16);
    cb_reserve_back(CB_Q, nr * V_HD);
    cb_reserve_back(CB_KV, 2 * V_M * V_HD);
    const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(CB_KV);
    for (uint32_t rr = 0; rr < nr; ++rr) {
        const uint32_t r = r0 + rr;
        for (uint32_t d = 0; d < V_HD; ++d) {
            rdp(C_QKV_S, T16, r * V_NQKV + h * V_HD + d, aq + (rr * V_HD + d) * T16);
            rdp(C_QKV_S, T16, r * V_NQKV + V_D + h * V_HD + d, akv + (r * V_HD + d) * T16);
            rdp(C_QKV_S, T16, r * V_NQKV + 2 * V_D + h * V_HD + d, akv + ((V_M + r) * V_HD + d) * T16);
        }
    }
    noc_async_read_barrier();
    const uint32_t base = h * V_ATT_G;
    const uint32_t k_off = r0 * V_HD * T16;
    const uint32_t v_off = (V_M + r0) * V_HD * T16;
    const uint32_t chunk_bytes = nr * V_HD * T16;
    for (uint32_t pg = 0; pg < V_ATT_G; ++pg) {
        if (pg == g) {
            continue;
        }
        const uint32_t pl = base + pg;
        const uint32_t px = cra(C_NOCX0 + pl % NCOL), py = c.nocy[pl / NCOL];
        noc_async_write(akv + k_off, get_noc_addr(px, py, akv + k_off), chunk_bytes);
        noc_async_write(akv + v_off, get_noc_addr(px, py, akv + v_off), chunk_bytes);
    }
    noc_async_write_barrier();
    for (uint32_t pg = 0; pg < V_ATT_G; ++pg) {
        if (pg != g) {
            const uint32_t pl = base + pg;
            inc_w(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], S_KVX);
        }
    }
    st.kvx += V_ATT_G - 1;
    wait_ge(S_KVX, st.kvx);
    cb_push_back(CB_Q, nr * V_HD);
    cb_push_back(CB_KV, 2 * V_M * V_HD);
}

// 2x2 pixel-shuffle (fp32 -> fp32): X_S [0..31, 32] (1024 patches x 1024) -> SHUF_S [8, 128] (256 x 4096)
EVO_OS void run_pshuf(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t src_base = A + L.stage;
    const uint32_t dst_addr = src_base + 2 * T32;
    const auto out_acc = dram(C_SHUF_S, T32);
    for (uint32_t it = c.lin; it < o.items; it += NCORES) {
        const uint32_t ro = it / V_SHUF_K;
        const uint32_t col = it % V_SHUF_K;
        const uint32_t blk = col / V_D;  // 0..3: 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
        const uint32_t ct = col % V_D;
        const uint32_t dh = blk >> 1;
        const uint32_t dw = blk & 1u;
        rdp(C_X_S, T32, (4 * ro + dh) * V_D + ct, src_base);
        rdp(C_X_S, T32, (4 * ro + 2 + dh) * V_D + ct, src_base + T32);
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
        for (uint32_t r_out = 0; r_out < 32; ++r_out) {
            const uint32_t lh = r_out >> 4;   // 0 or 1
            const uint32_t ow = r_out & 15u;  // 0..15
            const uint32_t r_src = (ow << 1) + dw;
            volatile tt_l1_ptr uint32_t* src =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_base + lh * T32);
            // FP32 tile face layout: face (r>>4)*2 + f, 256 uint32/face, 16 uint32/row
            const uint32_t sb = (r_src >> 4) * 512 + (r_src & 15u) * 16;
            const uint32_t db = (r_out >> 4) * 512 + (r_out & 15u) * 16;
            for (uint32_t w = 0; w < 16; ++w) {
                dst[db + w] = src[sb + w];
                dst[db + 256 + w] = src[sb + 256 + w];
            }
        }
        asm volatile("fence" ::: "memory");
        noc_async_write_page(it, out_acc, dst_addr);
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}

EVO_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    uint32_t arg0 = 0;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_NORM && c.lin < o.items) {
        kind = K_NORM;
        arg0 = (o.what == W_PROJ_LN) ? NCG_P : NCG_V;
    } else if (o.kind == K_ATTN && c.lin < o.items) {
        kind = K_ATTN;
        arg0 = ((c.lin % V_ATT_G) < 5) ? 6 : 3;
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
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
    const uint32_t off[OA_N] = {L.in0, L.w, L.s16, L.s32, L.o16, L.o32, L.x32, L.scr, L.r,
                                L.q,   L.kv, L.ss, L.m,   L.op_, L.pm,  L.pl,  L.d};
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
                    if (c.lin < o.items) {
                        norm_read(o, c, L, A, st);
                    }
                    break;
                case K_ATTN:
                    if (c.lin < o.items) {
                        attn_read(o, c, L, A, st);
                    }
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
