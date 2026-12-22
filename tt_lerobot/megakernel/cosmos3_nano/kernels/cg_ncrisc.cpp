// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3N_GEN_DENOISE) NCRISC (NoC 0):
//   - Reads runtime CTRL_SCHED (num_steps + per-step UniPC/Euler coefficients) once at boot
//   - Loops step = 0 .. num_steps - 1:
//       W_GEN_IN reads, 36L (RMSNorm, MM_R weight feeder/receiver + streamed residual, QK-RoPE, Joint GQA 4:1 Attn),
//       W_RMS_FIN, W_GEN_OUT (llm2vae/llm2action + flow state reads)
//   - Sends K_DONE to TRISC after final step
#include "api/dataflow/dataflow_api.h"
#include "cg_defs.hpp"

using namespace c3n;
using namespace cg;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
C3_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

C3_OS void load_core(Core& c) {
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

FORCE_INLINE void share_oplay(const Op& o, const Lay& L, uint32_t gop) {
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
    *s_ptr(S_OPK) = gop + 1;
}

C3_OS void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t gop) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t p0 = mm_pair0(o, c.x);
    const uint32_t nq = mm_nq(o);
    const uint32_t pt = mm_page_tiles(o), wpages = np * nq, itiles = o.piece, ct = o.ct;
    cb_point(CB_W8, A + L.w, L.w_slots * pt, T8);
    cb_point(CB_IN0, A + L.in0, nq * itiles, T16);
    const bool has_res = (o.res != 0);
    if (has_res) {
        cb_point(CB_S32, A + L.s32, 2 * ct, T32);
    }
    const uint32_t fl = gop << 16;
    const uint32_t spairs = has_res ? np : 0;
    uint32_t ip = 0, wc = 0, wp = 0, sp = 0;
    while (ip < nq || wp < wpages || sp < spairs) {
        if (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
            cb_push_back(CB_IN0, itiles);
            ++ip;
        }
        if (wc < wpages && cb_free(CB_W8) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(CB_W8, pt);
            ++wp;
        }
        if (sp < spairs && cb_free(CB_S32) >= ct) {
            cb_reserve_back(CB_S32, ct);
            const uint32_t as = get_write_ptr(CB_S32);
            const uint32_t p = p0 + sp;
            for (uint32_t t = 0; t < ct; ++t) {
                rdp(C_X_G, T32, c.y * D_T + ct * p + t, as + t * T32);
            }
            noc_async_read_barrier();
            cb_push_back(CB_S32, ct);
            ++sp;
        }
    }
}

struct NState {
    uint32_t wbase[10] = {};
    uint32_t nr = 0;
};

C3_OS void feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t gop, NState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(C_WG0 + o.layer);
    const uint32_t off = mm_arena_off(o), p0 = mm_pair0(o, c.x);
    const uint32_t s0 = A + L.stage, dst = A + L.w;
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[nr - 1];
    auto issue = [&](uint32_t j) {
        const uint32_t g = p0 * nq + j;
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
            (gop << 16) + j + 1);
        if (j + 2 < pages) {
            issue(j + 2);
        }
    }
    noc_async_read_set_trid(0);
    for (uint32_t r = 0; r < nr; ++r) {
        st.wbase[r] += pages;
    }
}

C3_OS void norm_read(const Op& o, const Core& c, const Lay& L, uint32_t A, NState& st) {
    cb_point(CB_X32, A + L.x32, NORM_K, T32);
    cb_point(CB_R, A + L.r, NCG, T32);
    const uint32_t r = c.lin / NCG, grp = c.lin % NCG, c0 = grp * NORM_K;
    cb_reserve_back(CB_X32, NORM_K);
    const uint32_t ax = get_write_ptr(CB_X32);
    for (uint32_t t = 0; t < NORM_K; ++t) {
        rdp(C_X_G, T32, r * D_T + c0 + t, ax + t * T32);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X32, NORM_K);
    cb_reserve_back(CB_R, NCG);
    st.nr += NCG;
    wait_ge(S_NR, st.nr);
    cb_push_back(CB_R, NCG);
}

C3_OS void qk_rope_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_Q, A + L.q, HD_T, T16);
    cb_point(CB_S16, A + L.s16, 3 * HD_T, T16);
    constexpr uint32_t HS_TOT = H_Q + H_KV;
    for (uint32_t it = c.lin; it < o.items; it += NCORES) {
        const uint32_t r = it / HS_TOT;
        const uint32_t hs = it % HS_TOT;
        const bool is_q = (hs < H_Q);
        const uint32_t w_base = o.layer * (2 * HD_T) + (is_q ? 0u : HD_T);
        cb_reserve_back(CB_Q, HD_T);
        cb_reserve_back(CB_S16, 3 * HD_T);
        const uint32_t aq = get_write_ptr(CB_Q);
        const uint32_t as = get_write_ptr(CB_S16);
        for (uint32_t d = 0; d < HD_T; ++d) {
            if (is_q) {
                rdp(C_Q_G, T16, (hs * GT + r) * HD_T + d, aq + d * T16);
            } else {
                const uint32_t kh = hs - H_Q;
                rdp(C_K_G, T16, r * NKV_T + kh * HD_T + d, aq + d * T16);
            }
            rdp(C_GVEC, T16, w_base + d, as + d * T16);
            rdp(C_COS_G, T16, r * HD_T + d, as + (HD_T + d) * T16);
            rdp(C_SIN_G, T16, r * HD_T + d, as + (2 * HD_T + d) * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, HD_T);
        cb_push_back(CB_S16, 3 * HD_T);
    }
}

C3_OS void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_Q, A + L.q, GQA * HD_T, T16);
    cb_point(CB_KV, A + L.kv, 2 * NKT * HD_T, T16);
    cb_point(CB_MSK, A + L.msk, NKT, T16);
    const uint32_t r = c.lin / H_KV, g = c.lin % H_KV;
    const uint32_t kv_layer_off = o.layer * MAX_PT * NKV_T;
    cb_reserve_back(CB_Q, GQA * HD_T);
    cb_reserve_back(CB_KV, 2 * NKT * HD_T);
    cb_reserve_back(CB_MSK, NKT);
    const uint32_t aq = get_write_ptr(CB_Q), akv = get_write_ptr(CB_KV), am = get_write_ptr(CB_MSK);
    for (uint32_t hh = 0; hh < GQA; ++hh) {
        const uint32_t h = g * GQA + hh;
        for (uint32_t d = 0; d < HD_T; ++d) {
            rdp(C_Q_G, T16, (h * GT + r) * HD_T + d, aq + (hh * HD_T + d) * T16);
        }
    }
    // Prefix KV [0..PT-1] from Stage 1 K_ALL / V_ALL
    for (uint32_t t = 0; t < PT; ++t) {
        rdp(C_MASK_G, T16, t, am + t * T16);
        for (uint32_t d = 0; d < HD_T; ++d) {
            rdp(C_K_ALL, T16, kv_layer_off + t * NKV_T + g * HD_T + d, akv + (t * HD_T + d) * T16);
            rdp(C_V_ALL, T16, kv_layer_off + t * NKV_T + g * HD_T + d, akv + ((NKT + t) * HD_T + d) * T16);
        }
    }
    // Generation KV [PT..PT+GT-1] from K_G / V_G
    for (uint32_t t = 0; t < GT; ++t) {
        const uint32_t kt = PT + t;
        rdp(C_MASK_G, T16, kt, am + kt * T16);
        for (uint32_t d = 0; d < HD_T; ++d) {
            rdp(C_K_G, T16, t * NKV_T + g * HD_T + d, akv + (kt * HD_T + d) * T16);
            rdp(C_V_G, T16, t * NKV_T + g * HD_T + d, akv + ((NKT + kt) * HD_T + d) * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_Q, GQA * HD_T);
    cb_push_back(CB_KV, 2 * NKT * HD_T);
    cb_push_back(CB_MSK, NKT);
}

C3_OS void gen_in_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t r = c.lin / NCG, grp = c.lin % NCG, c0 = grp * NORM_K;
    const bool is_act = (r == VID_T);
    const uint32_t kin = is_act ? ACT_DIM_T : PATCH_T;
    const uint32_t n16 = 2 * NORM_K + (is_act ? 0u : 1u);

    cb_point(CB_X32, A + L.x32, kin, T32);
    cb_point(CB_W16, A + L.w, NORM_K * kin, T16);
    cb_point(CB_S16, A + L.s16, n16, T16);
    cb_reserve_back(CB_X32, kin);
    cb_reserve_back(CB_W16, NORM_K * kin);
    cb_reserve_back(CB_S16, n16);

    const uint32_t ax = get_write_ptr(CB_X32);
    const uint32_t aw = get_write_ptr(CB_W16);
    const uint32_t as = get_write_ptr(CB_S16);

    for (uint32_t k = 0; k < kin; ++k) {
        if (is_act) {
            rdp(C_X_ACT, T32, k, ax + k * T32);
        } else {
            rdp(C_X_VID, T32, r * PATCH_T + k, ax + k * T32);
        }
    }
    const uint32_t w_arg = is_act ? C_W_A2L : C_W_V2L;
    const uint32_t b_arg = is_act ? C_B_A2L : C_B_V2L;
    const uint32_t t_base = o.step * D_T + c0;
    for (uint32_t j = 0; j < NORM_K; ++j) {
        const uint32_t col = c0 + j;
        for (uint32_t k = 0; k < kin; ++k) {
            rdp(w_arg, T16, col * kin + k, aw + (j * kin + k) * T16);
        }
        rdp(b_arg, T16, col, as + j * T16);
        rdp(C_TEMB, T16, t_base + j, as + (NORM_K + j) * T16);
    }
    if (!is_act) {
        rdp(C_VMASK, T16, r, as + 2 * NORM_K * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X32, kin);
    cb_push_back(CB_W16, NORM_K * kin);
    cb_push_back(CB_S16, n16);
}

C3_OS void gen_out_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const bool is_act = (c.lin >= VID_T * PATCH_T);
    const uint32_t r = is_act ? VID_T : (c.lin / PATCH_T);
    const uint32_t col = is_act ? (c.lin - VID_T * PATCH_T) : (c.lin % PATCH_T);

    cb_point(CB_IN0, A + L.in0, D_T, T16);
    cb_point(CB_W16, A + L.w, D_T, T16);
    cb_point(CB_S16, A + L.s16, 2, T16);
    cb_point(CB_S32, A + L.s32, 4, T32);
    cb_reserve_back(CB_IN0, D_T);
    cb_reserve_back(CB_W16, D_T);
    cb_reserve_back(CB_S16, 2);
    cb_reserve_back(CB_S32, 4);

    const uint32_t ai = get_write_ptr(CB_IN0);
    const uint32_t aw = get_write_ptr(CB_W16);
    const uint32_t as16 = get_write_ptr(CB_S16);
    const uint32_t as32 = get_write_ptr(CB_S32);

    const uint32_t w_arg = is_act ? C_W_L2A : C_W_L2V;
    const uint32_t b_arg = is_act ? C_B_L2A : C_B_L2V;
    for (uint32_t k = 0; k < D_T; ++k) {
        rdp(C_XN_G, T16, r * D_T + k, ai + k * T16);
        rdp(w_arg, T16, col * D_T + k, aw + k * T16);
    }
    rdp(b_arg, T16, col, as16);
    if (is_act) {
        rdp(C_AMASK, T16, col, as16 + T16);
        rdp(C_X_ACT, T32, col, as32 + 0 * T32);
        rdp(C_XL_ACT, T32, col, as32 + 1 * T32);
        rdp(C_M0_ACT, T32, col, as32 + 2 * T32);
        rdp(C_M1_ACT, T32, col, as32 + 3 * T32);
    } else {
        rdp(C_VMASK, T16, r, as16 + T16);
        const uint32_t idx = r * PATCH_T + col;
        rdp(C_X_VID, T32, idx, as32 + 0 * T32);
        rdp(C_XL_VID, T32, idx, as32 + 1 * T32);
        rdp(C_M0_VID, T32, idx, as32 + 2 * T32);
        rdp(C_M1_VID, T32, idx, as32 + 3 * T32);
    }
    noc_async_read_barrier();
    cb_push_back(CB_IN0, D_T);
    cb_push_back(CB_W16, D_T);
    cb_push_back(CB_S16, 2);
    cb_push_back(CB_S32, 4);
}

C3_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A, const volatile tt_l1_ptr uint32_t* ctrl) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    uint32_t nitems = 0;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_QK_ROPE && c.lin < o.items) {
        kind = K_QK_ROPE;
        nitems = (o.items - c.lin + NCORES - 1) / NCORES;
    } else if (o.kind != K_NOP && c.lin < o.items) {
        kind = o.kind;
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
    d[OD_LAYER] = o.layer;
    d[OD_STEP] = o.step;
    d[OD_KT] = o.kt;
    d[OD_PIECE] = o.piece;
    if (o.kind == K_MM) {
        d[OD_NP] = mm_pairs(o, c.x);
        d[OD_P0] = mm_pair0(o, c.x);
    }
    d[OD_EPI] = o.epi;
    d[OD_RES] = o.res;
    d[OD_CT] = o.ct;
    d[OD_WSLOTS] = L.w_slots;
    d[OD_NITEMS] = nitems;
    const uint32_t off[OA_N] = {L.in0, L.w,   L.s16, L.s32, L.o16, L.o32, L.x32, L.scr, L.r,
                                L.q,   L.kv,  L.msk, L.ss,  L.m,   L.pl,  L.op_, L.pm,  L.d};
    for (uint32_t i = 0; i < OA_N; ++i) {
        d[OD_A + i] = A + off[i];
    }
    if (kind == K_GEN_OUT) {
        const uint32_t sb = CTRL_HEADER_WORDS + CTRL_WORDS_PER_STEP * o.step;
        for (uint32_t j = 0; j < 9; ++j) {
            d[OD_SCH0 + j] = ctrl[sb + j];
        }
    }
    cb_push_back(CB_OPD, 1);
}

C3_OS void push_done() {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    d[OD_KIND] = K_DONE;
    cb_push_back(CB_OPD, 1);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    // Load resident constants & runtime CTRL_SCHED once at boot
    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }
    const uint32_t ctrl_addr = cbase(CB_CTRL);
    rdp(C_CTRL, CTRL_BYTES, 0, ctrl_addr);
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(CB_CONST, CST_N);

    volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_addr);
    const uint32_t num_steps = ctrl[0];
    *s_ptr(S_NSTEPS) = num_steps;
    asm volatile("fence" ::: "memory");

    const uint32_t A = cbase(CB_ARENA);
    NState st;
    uint32_t gop = 0;
    for (uint32_t step = 0; step < num_steps; ++step) {
        for (uint32_t op = 0; op < OPS_PER_STEP; ++op, ++gop) {
            const Op o = describe(op, step);
            const Lay L = layout(o);
            share_oplay(o, L, gop);
            push_opd(o, L, c, A, ctrl);
            switch (o.kind) {
                case K_MM:
                    if (c.y < o.nb) {
                        mm_receive(o, c, L, A, gop);
                    } else if (c.y == WF_Y) {
                        feed_w(o, c, L, A, gop, st);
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
                case K_GEN_IN:
                    if (c.lin < o.items) {
                        gen_in_read(o, c, L, A);
                    }
                    break;
                case K_GEN_OUT:
                    if (c.lin < o.items) {
                        gen_out_read(o, c, L, A);
                    }
                    break;
                default: break;
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            *s_ptr(S_NCDONE) = gop + 1;
            wait_ge(S_GO, gop + 1);
        }
    }
    push_done();
    noc_async_full_barrier();
}
