// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (FASTWAM_VIDEO_PREFILL) NCRISC (NoC 0, X-first) — v4 Pure DRAM Reader + Own-Row ΔY=0 IN0 Feeder:
//   - Boot-preloads ALL VidOp[NOPS] into CB_OPTAB once (ZERO per-op optab DRAM reads!)
//   - Weight feeders (WF0=y4, WF1=y9, WF_Y=y8): pure continuous depth-6 trid DRAM weight reader on NoC-0
//     -> 8-slot L1 ring -> local BRISC (NoC-1 -Y 4-hop disjoint vertical linked mcast)!
//   - M==4 Case A IN0: x=0..nq-1 on ALL 8 compute rows (y=0..3, 5..8) read 16-tile piece on NoC-0 + ΔY=0 own-row mcast!
//   - M==4 Case B IN0 (FFN.2): x=0 on ALL 8 compute rows reads depth-2 trid IN0 on NoC-0 + ΔY=0 linked own-row mcast!
//   - M!=4 IN0: y=9, x<m_t reads depth-2 trid IN0 on NoC-0 + disjoint row mcast!
//   - ZERO horizontal multicasts on NoC-1 -> 100% collision-free NoC-0 DRAM + NoC-1 vertical weight mcasts!
#include "api/dataflow/dataflow_api.h"
#include "fp_defs.hpp"

using namespace fw;
using namespace fp;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
FW_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
FORCE_INLINE void mcast_flag(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ndst,
    uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flg_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(x0, y0, x1, y1, dst), bytes, ndst, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, wf0y, wf1y, ifx, ify, hubx, huby, colx, rowy, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocx[12];
    uint32_t nocy[GRID_Y];
};

FW_OS void load_core(Core& c) {
    c.x = rta(R_X); c.y = rta(R_Y); c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX); c.wfy = rta(R_WFY); c.wf0y = rta(R_WF0Y); c.wf1y = rta(R_WF1Y);
    c.ifx = rta(R_IFX); c.ify = rta(R_IFY);
    c.hubx = rta(R_HUBX); c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX); c.rowy = rta(R_ROWY);
    c.rowx0 = rta(R_ROWX0); c.rowx1 = rta(R_ROWX1);
    c.gx0 = rta(R_GX0); c.gy0 = rta(R_GY0); c.gx1 = rta(R_GX1); c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < 12; ++i) c.nocx[i] = rta(R_NOCX0 + i);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
}

struct NState {
    uint32_t ibase[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t fbase = 0;
    uint32_t in0_gen = 0;
    uint32_t nr_arr = 0;
    uint32_t kv_rdy = 0;
};

FW_OS void push_opd(uint32_t kind, uint32_t flags, uint32_t kt, uint32_t np, uint32_t a0, uint32_t a1, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    d[OD_KIND]  = kind;
    d[OD_FLAGS] = flags;
    d[OD_KT]    = kt;
    d[OD_NP]    = np;
    d[OD_ARG0]  = a0;
    d[OD_ARG1]  = a1;
    d[OD_BASE]  = A;
    cb_push_back(CB_OPD, 1);
}

// ------------------------------------------------------------------ OP_MM
// Dual-NoC Weight Feeder (NCRISC half = pure continuous depth-6 trid DRAM reader on NoC-0 X-first!):
//   Fills 8-slot L1 staging ring `A + (j & 7) * pb` and bumps `S_F_PROD` for local BRISC (NoC-1 vertical mcast)!
FW_HOT void feed_weights_ncrisc(const VidOp& op, const Core& c, uint32_t A, uint32_t grp, bool dual, NState& st) {
    const bool single = (op.flags & MF_SINGLE) != 0;
    const uint32_t col_w = single ? 1 : 2;
    const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
    const uint32_t n_vcols = dual ? (2 * NCOL) : NCOL;
    const uint32_t vc = (dual ? (1 - grp) : grp) * NCOL + c.x;
    const uint32_t np = vcol_np(n_items, vc, n_vcols);
    if (np == 0) return;
    const uint32_t p0 = vcol_p0(n_items, vc, n_vcols);
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const bool wbf16 = (op.flags & MF_WBF16) != 0;
    const uint32_t piece = (op.k_t < PIECE) ? op.k_t : PIECE;
    const uint32_t nq = op.k_t / piece;
    const uint32_t pages = np * nq;
    const uint32_t pb = col_w * piece * (wbf16 ? T16 : T8);
    const uint32_t warena = cra(C_WA0 + op.w_arena_id);

    auto issue = [&](uint32_t k) {
        if (k >= F_SLOTS) wait_ge(S_F_CONS, st.fbase + k - F_SLOTS + 1);
        const uint32_t g = largek ? ((k / np) * n_items + (p0 + (k % np))) : (p0 * nq + k);
        const uint32_t slot = g >> 3;
        const uint32_t bank = (g + slot) & 7;  // swizzled 8-bank bijection
        noc_async_read_set_trid(1 + (k % F_DEPTH));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, warena + op.w_off + slot * pb),
            A + (k & (F_SLOTS - 1)) * pb, pb);
    };

    const uint32_t init_d = (pages < F_DEPTH) ? pages : F_DEPTH;
    for (uint32_t k = 0; k < init_d; ++k) issue(k);

    uint32_t tr = 0;
    for (uint32_t j = 0; j < pages; ++j) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + tr)) {
        }
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        *s_ptr(S_F_PROD) = st.fbase + j + 1;
        asm volatile("fence" ::: "memory");
        if (j + F_DEPTH < pages) issue(j + F_DEPTH);
        if (++tr == F_DEPTH) tr = 0;
    }
    noc_async_read_set_trid(0);
    st.fbase += pages;
}

// Single-group (!dual: M=1 or M=5) IN0 feeder on NCRISC (NoC-0: X-first DRAM read + disjoint row mcast!)
FW_HOT void feed_inputs_single(const VidOp& op, const Core& c, uint32_t A, uint32_t oi) {
    const uint32_t r = c.x;
    const uint32_t piece = (op.k_t < PIECE) ? op.k_t : PIECE;
    const uint32_t nq = op.k_t / piece;
    const uint32_t pb = piece * T16;
    const uint32_t s0 = A;
    const uint32_t dst_base = A + MMA_IN0;
    const uint32_t ry = c.nocy[r];
    const auto acc_in = dram(C_BUF0 + op.src_buf, T16);

    auto issue_q = [&](uint32_t q) {
        const uint32_t s = s0 + (q & 1) * pb;
        noc_async_read_set_trid(1 + (q & 1));
        for (uint32_t k = 0; k < piece; ++k) {
            noc_async_read_page((op.src_r0 + r) * op.k_t + q * piece + k, acc_in, s + k * T16);
        }
    };
    issue_q(0);
    if (nq > 1) issue_q(1);
    for (uint32_t q = 0; q < nq; ++q) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (q & 1))) {
        }
        invalidate_l1_cache();
        mcast_flag(
            c.rowx0, ry, c.rowx1, ry, NCOL,
            s0 + (q & 1) * pb, dst_base + q * pb, pb,
            S_SRC_I, S_I_VAL, (oi << 16) + q + 1);
        if (q + 2 < nq) issue_q(q + 2);
    }
    noc_async_read_set_trid(0);
}

FW_HOT void mm_compute_ncrisc(const VidOp& op, const Core& c, uint32_t A, uint32_t oi, bool dual, NState& st) {
    const uint32_t grp = (dual && c.y >= 5) ? 1 : 0;
    const uint32_t r = (dual && c.y >= 5) ? (c.y - 5) : c.y;
    const bool single = (op.flags & MF_SINGLE) != 0;
    const uint32_t col_w = single ? 1 : 2;
    const uint32_t n_vcols = dual ? (2 * NCOL) : NCOL;
    const uint32_t vc = (dual ? (1 - grp) : grp) * NCOL + c.x;
    const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
    const uint32_t np = vcol_np(n_items, vc, n_vcols);
    if (np == 0) return;
    const uint32_t p0 = vcol_p0(n_items, vc, n_vcols);
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const bool wbf16 = (op.flags & MF_WBF16) != 0;
    const bool has_bias = (op.flags & MF_HAS_BIAS) != 0;
    const bool has_res = (op.flags & (MF_RES_ADD | MF_RES_GATE)) != 0;
    const bool has_gate = (op.flags & MF_RES_GATE) != 0;
    const uint32_t piece = (op.k_t < PIECE) ? op.k_t : PIECE;
    const uint32_t nq = op.k_t / piece;
    const uint32_t wcb = wbf16 ? CB_W16 : CB_W8;
    const uint32_t wt_bytes = wbf16 ? T16 : T8;
    const uint32_t w_slots = mm_w_slots(largek, wbf16, single);
    const uint32_t pt = col_w * piece;
    const uint32_t wpages = np * nq;
    const uint32_t fl = oi << 16;
    const uint32_t my_wfy = dual ? ((grp == 0) ? c.wf0y : c.wf1y) : c.wfy;

    if (!largek) {
        cb_point(CB_IN0, A + MMA_IN0, op.k_t, T16);
        cb_point(wcb, A + MMA_W, w_slots * pt, wt_bytes);

        // Immediately send all initial weight credits in ONE batch -> feeders stream weights during IN0!
        uint32_t wc = (wpages < w_slots) ? wpages : w_slots;
        inc_w(c.wfx, my_wfy, S_W_RDY0 + r, wc);

        const auto acc_vec = dram(C_VEC, T16);
        const auto acc_xv = dram(C_BUF0 + B_XV, T32);

        // Dual-group Case A IN0 on NoC-0 (own-row ΔY=0! Zero NoC-1 horizontal interference!)
        bool in0_sender = false;
        uint32_t in0_l1 = 0;
        uint32_t in0_bytes = piece * T16;
        if (dual) {
            ++st.in0_gen;
            if (c.x < nq) {
                in0_sender = true;
                in0_l1 = A + MMA_IN0 + c.x * in0_bytes;
                const auto acc_in = dram(C_BUF0 + op.src_buf, T16);
                const uint32_t base_pg = (op.src_r0 + r) * op.k_t + c.x * piece;
                noc_async_read_set_trid(1);
                for (uint32_t k = 0; k < piece; ++k) {
                    noc_async_read_page(base_pg + k, acc_in, in0_l1 + k * T16);
                }
                noc_async_read_set_trid(0);
            }
        }

        if (single) {
            const uint32_t s16_tot = (has_bias ? np : 0) + (has_gate ? np : 0);
            if (s16_tot > 0) cb_point(CB_S16, A + MMA_S16, s16_tot, T16);
            if (has_res) cb_point(CB_S32, A + MMA_S32, np, T32);
            bool side_done = (s16_tot == 0 && !has_res);
            if (!side_done) {
                noc_async_read_set_trid(5);
                if (s16_tot > 0) {
                    cb_reserve_back(CB_S16, s16_tot);
                    uint32_t dst16 = get_write_ptr(CB_S16);
                    if (has_bias) {
                        for (uint32_t j = 0; j < np; ++j)
                            noc_async_read_page(op.vec0_off + p0 + j, acc_vec, dst16 + j * T16);
                        dst16 += np * T16;
                    }
                    if (has_gate) {
                        for (uint32_t j = 0; j < np; ++j)
                            noc_async_read_page(op.vec1_off + p0 + j, acc_vec, dst16 + j * T16);
                    }
                }
                if (has_res) {
                    cb_reserve_back(CB_S32, np);
                    const uint32_t dst32 = get_write_ptr(CB_S32);
                    for (uint32_t j = 0; j < np; ++j)
                        noc_async_read_page(r * 96 + p0 + j, acc_xv, dst32 + j * T32);
                }
                noc_async_read_set_trid(0);
            }

            uint32_t ip = 0, wp = 0;
            while (ip < nq || wp < wpages || !side_done || in0_sender) {
                if (in0_sender && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1)) {
                    invalidate_l1_cache();
                    asm volatile("fence" ::: "memory");
                    noc_async_write_multicast(
                        in0_l1, mcast_addr(c.rowx0, c.rowy, c.rowx1, c.rowy, in0_l1),
                        in0_bytes, NCOL - 1, false);
                    noc_async_write_barrier();
                    *s_ptr(S_SRC_IN0) = st.in0_gen;
                    *s_ptr(S_IN0_D0 + c.x) = st.in0_gen;
                    noc_semaphore_set_multicast(
                        s_addr(S_SRC_IN0), mcast_addr(c.rowx0, c.rowy, c.rowx1, c.rowy, s_addr(S_IN0_D0 + c.x)),
                        NCOL - 1);
                    noc_async_writes_flushed();
                    in0_sender = false;
                }
                if (ip < nq) {
                    const bool ready = dual ? (s_read(S_IN0_D0 + ip) >= st.in0_gen) : (s_read(S_I_VAL) >= fl + ip + 1);
                    if (ready) {
                        cb_push_back(CB_IN0, piece);
                        ++ip;
                    }
                }
                if (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
                    inc_w(c.wfx, my_wfy, S_W_RDY0 + r);
                    ++wc;
                }
                if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
                    cb_push_back(wcb, pt);
                    ++wp;
                }
                if (!side_done && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 5)) {
                    invalidate_l1_cache();
                    asm volatile("" ::: "memory");
                    if (s16_tot > 0) cb_push_back(CB_S16, s16_tot);
                    if (has_res) cb_push_back(CB_S32, np);
                    side_done = true;
                }
            }
        } else {
            const uint32_t s16_n = (has_bias ? 2 : 0) + (has_gate ? 2 : 0);
            if (s16_n > 0) cb_point(CB_S16, A + MMA_S16, 2 * s16_n, T16);
            if (has_res) cb_point(CB_S32, A + MMA_S32, 4, T32);

            uint32_t ip = 0, wp = 0, p_issued = 0, p_pushed = 0;
            if (s16_n == 0 && !has_res) p_issued = p_pushed = np;

            while (ip < nq || wp < wpages || p_pushed < np || in0_sender) {
                if (in0_sender && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1)) {
                    invalidate_l1_cache();
                    asm volatile("fence" ::: "memory");
                    noc_async_write_multicast(
                        in0_l1, mcast_addr(c.rowx0, c.rowy, c.rowx1, c.rowy, in0_l1),
                        in0_bytes, NCOL - 1, false);
                    noc_async_write_barrier();
                    *s_ptr(S_SRC_IN0) = st.in0_gen;
                    *s_ptr(S_IN0_D0 + c.x) = st.in0_gen;
                    noc_semaphore_set_multicast(
                        s_addr(S_SRC_IN0), mcast_addr(c.rowx0, c.rowy, c.rowx1, c.rowy, s_addr(S_IN0_D0 + c.x)),
                        NCOL - 1);
                    noc_async_writes_flushed();
                    in0_sender = false;
                }
                if (ip < nq) {
                    const bool ready = dual ? (s_read(S_IN0_D0 + ip) >= st.in0_gen) : (s_read(S_I_VAL) >= fl + ip + 1);
                    if (ready) {
                        cb_push_back(CB_IN0, piece);
                        ++ip;
                    }
                }
                if (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
                    inc_w(c.wfx, my_wfy, S_W_RDY0 + r);
                    ++wc;
                }
                if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
                    cb_push_back(wcb, pt);
                    ++wp;
                }
                if (p_pushed < p_issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 5)) {
                    invalidate_l1_cache();
                    asm volatile("" ::: "memory");
                    if (s16_n > 0) cb_push_back(CB_S16, s16_n);
                    if (has_res) cb_push_back(CB_S32, 2);
                    ++p_pushed;
                }
                if (p_issued == p_pushed && p_issued < np &&
                    (s16_n == 0 || cb_free(CB_S16) >= s16_n) && (!has_res || cb_free(CB_S32) >= 2)) {
                    const uint32_t c0 = 2 * (p0 + p_issued);
                    noc_async_read_set_trid(5);
                    if (s16_n > 0) {
                        cb_reserve_back(CB_S16, s16_n);
                        uint32_t dst16 = get_write_ptr(CB_S16);
                        if (has_bias) {
                            noc_async_read_page(op.vec0_off + c0 + 0, acc_vec, dst16);
                            noc_async_read_page(op.vec0_off + c0 + 1, acc_vec, dst16 + T16);
                            dst16 += 2 * T16;
                        }
                        if (has_gate) {
                            noc_async_read_page(op.vec1_off + c0 + 0, acc_vec, dst16);
                            noc_async_read_page(op.vec1_off + c0 + 1, acc_vec, dst16 + T16);
                        }
                    }
                    if (has_res) {
                        cb_reserve_back(CB_S32, 2);
                        const uint32_t dst32 = get_write_ptr(CB_S32);
                        noc_async_read_page(r * 96 + c0 + 0, acc_xv, dst32);
                        noc_async_read_page(r * 96 + c0 + 1, acc_xv, dst32 + T32);
                    }
                    noc_async_read_set_trid(0);
                    ++p_issued;
                }
            }
        }
    } else {
        // Case B (FFN.2, K_t = 448, MF_SINGLE, np <= 5):
        //   x == 0 on ALL 8 compute rows feeds ONLY its OWN row (ΔY=0, linked=true on NoC-0 -> 0 NoC-1 interference!)
        cb_point(CB_IN0, A + MMB_IN0, IN0_SLOTS * piece, T16);
        cb_point(wcb, A + MMB_W, w_slots * pt, wt_bytes);
        const uint32_t nt_out = col_w * np;
        cb_point(CB_S16, A + MMB_S16, 2 * nt_out, T16);
        cb_point(CB_S32, A + MMB_S32, nt_out, T32);

        // Immediately send all initial weight credits in ONE batch!
        uint32_t wc = (wpages < w_slots) ? wpages : w_slots;
        inc_w(c.wfx, my_wfy, S_W_RDY0 + r, wc);

        // Pre-issue non-blocking trid=5 side reads!
        cb_reserve_back(CB_S16, 2 * nt_out);
        cb_reserve_back(CB_S32, nt_out);
        const uint32_t b_l1 = get_write_ptr(CB_S16);
        const uint32_t g_l1 = b_l1 + nt_out * T16;
        const uint32_t r_l1 = get_write_ptr(CB_S32);
        const uint32_t c0 = col_w * p0;
        const auto acc_vec = dram(C_VEC, T16);
        const auto acc_xv = dram(C_BUF0 + B_XV, T32);
        noc_async_read_set_trid(5);
        for (uint32_t j = 0; j < nt_out; ++j) {
            noc_async_read_page(op.vec0_off + c0 + j, acc_vec, b_l1 + j * T16);
            noc_async_read_page(op.vec1_off + c0 + j, acc_vec, g_l1 + j * T16);
            noc_async_read_page(r * 96 + c0 + j, acc_xv, r_l1 + j * T32);
        }
        noc_async_read_set_trid(0);
        bool side_done = false;

        const uint32_t pb_in0 = PIECE * T16;
        const uint32_t s0_in0 = A + MMB_ISTAGE;
        const uint32_t dst_in0 = A + MMB_IN0;
        const auto acc_in = dram(C_BUF0 + op.src_buf, T16);
        auto issue_q = [&](uint32_t q) {
            const uint32_t s = s0_in0 + (q & 1) * pb_in0;
            noc_async_read_set_trid(1 + (q & 1));
            for (uint32_t k = 0; k < PIECE; ++k) {
                noc_async_read_page((op.src_r0 + r) * op.k_t + q * PIECE + k, acc_in, s + k * T16);
            }
            noc_async_read_set_trid(0);
        };

        const bool is_if = (c.x == 0);
        uint32_t q_sent = 0;
        if (is_if) {
            issue_q(0);
            if (nq > 1) issue_q(1);
        }

        const uint32_t if_x = c.nocx[0];
        const uint32_t if_y = c.rowy;
        uint32_t ic = 0, ip = 0, wp = 0;
        while (ip < nq || wp < wpages || !side_done) {
            if (is_if) {
                if (q_sent < nq &&
                    cb_free(CB_IN0) >= piece &&
                    ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (q_sent & 1))) {
                    bool all_rdy = true;
                    for (uint32_t cx = 1; cx < NCOL; ++cx) {
                        if (s_read(S_I_RDY0 + cx) < st.ibase[cx] + q_sent + 1) {
                            all_rdy = false;
                            break;
                        }
                    }
                    if (all_rdy) {
                        invalidate_l1_cache();
                        asm volatile("fence" ::: "memory");
                        const uint32_t src_q = s0_in0 + (q_sent & 1) * pb_in0;
                        const uint32_t dst_q = dst_in0 + (q_sent % IN0_SLOTS) * pb_in0;
                        const uint32_t flag_v = fl + q_sent + 1;
                        // 0-hop self-copy first, then ΔY=0 linked mcast to own row (100% disjoint across 8 rows!)
                        noc_async_write(src_q, get_noc_addr(c.colx, c.rowy, dst_q), pb_in0);
                        noc_async_write_barrier();
                        cb_push_back(CB_IN0, piece);
                        ++ip;
                        mcast_flag(
                            c.rowx0, c.rowy, c.rowx1, c.rowy, NCOL - 1,
                            src_q, dst_q, pb_in0, S_SRC_I, S_I_VAL, flag_v);
                        if (q_sent + 2 < nq) issue_q(q_sent + 2);
                        ++q_sent;
                    }
                }
            } else {
                if (ic < nq && cb_free(CB_IN0) >= (ic - ip + 1) * piece) {
                    inc_w(if_x, if_y, S_I_RDY0 + c.x);
                    ++ic;
                }
                if (ip < ic && s_read(S_I_VAL) >= fl + ip + 1) {
                    cb_push_back(CB_IN0, piece);
                    ++ip;
                }
            }
            if (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
                inc_w(c.wfx, my_wfy, S_W_RDY0 + r);
                ++wc;
            }
            if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
                cb_push_back(wcb, pt);
                ++wp;
            }
            if (!side_done && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 5)) {
                invalidate_l1_cache();
                asm volatile("" ::: "memory");
                cb_push_back(CB_S16, 2 * nt_out);
                cb_push_back(CB_S32, nt_out);
                side_done = true;
            }
        }
        if (is_if) {
            for (uint32_t cx = 1; cx < NCOL; ++cx) st.ibase[cx] += nq;
        }
    }
}

// ------------------------------------------------------------------ OP_NORM (Overlapped trid=1/2 CB_S16 reads!)
FW_HOT void run_norm_ncrisc(const VidOp& op, const Core& c, uint32_t A, uint32_t oi, NState& st) {
    uint32_t r = 0, g = 0;
    if (!norm_role(op.m_t, c.x, c.y, c.lin, r, g)) {
        push_opd(0xFF, 0, 0, 0, 0, 0, A);
        return;
    }
    const uint32_t ng = op.aux0;  // 24 (M=4) or 16 (M=5)
    const uint32_t tg = op.aux1;  // 4  (M=4) or 6  (M=5)
    const bool is_rms = (op.flags & NF_RMS) != 0;
    const bool is_rope = (op.flags & NF_ROPE) != 0;
    const bool in_fp32 = (op.flags & NF_IN_FP32) != 0;
    const bool is_aff = (op.flags & NF_AFFINE) != 0;
    const bool is_leader = (g == 0);
    const uint32_t c0 = g * tg;
    const uint32_t n_stat = is_rms ? 1 : 2;

    push_opd(OP_NORM, op.flags, op.k_t, tg, is_leader ? 1 : 0, ng, A);

    const uint32_t src_arg = C_BUF0 + op.src_buf;
    noc_async_read_set_trid(1);
    if (in_fp32) {
        cb_point(CB_X32, A + NM_X32, tg, T32);
        cb_reserve_back(CB_X32, tg);
        const uint32_t dst = get_write_ptr(CB_X32);
        const auto acc_x = dram(src_arg, T32);
        for (uint32_t i = 0; i < tg; ++i) noc_async_read_page((op.src_r0 + r) * 96 + c0 + i, acc_x, dst + i * T32);
    } else {
        cb_point(CB_X16, A + NM_X16, tg, T16);
        cb_reserve_back(CB_X16, tg);
        const uint32_t dst = get_write_ptr(CB_X16);
        const auto acc_x = dram(src_arg, T16);
        for (uint32_t i = 0; i < tg; ++i) noc_async_read_page((op.src_r0 + r) * 96 + c0 + i, acc_x, dst + i * T16);
    }

    const uint32_t s16_cnt = tg + (is_aff ? tg : 0) + (is_rope ? 4 : 0);
    cb_point(CB_S16, A + NM_S16, s16_cnt, T16);
    cb_reserve_back(CB_S16, s16_cnt);
    uint32_t sdst = get_write_ptr(CB_S16);
    const auto acc_vec = dram(C_VEC, T16);
    noc_async_read_set_trid(2);
    for (uint32_t i = 0; i < tg; ++i) noc_async_read_page(op.vec0_off + c0 + i, acc_vec, sdst + i * T16);
    sdst += tg * T16;
    if (is_aff) {
        for (uint32_t i = 0; i < tg; ++i) noc_async_read_page(op.vec1_off + c0 + i, acc_vec, sdst + i * T16);
        sdst += tg * T16;
    }
    if (is_rope) {
        const auto acc_rope = dram(C_ROPE, T16);
        noc_async_read_page(r * 2 + 0, acc_rope, sdst + 0 * T16);
        noc_async_read_page(r * 2 + 1, acc_rope, sdst + 1 * T16);
        noc_async_read_page(8 + r * 2 + 0, acc_rope, sdst + 2 * T16);
        noc_async_read_page(8 + r * 2 + 1, acc_rope, sdst + 3 * T16);
    }
    noc_async_read_set_trid(0);

    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1)) {
    }
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    if (in_fp32) cb_push_back(CB_X32, tg); else cb_push_back(CB_X16, tg);

    if (is_leader) {
        cb_point(CB_STAT, A + NM_STAT, n_stat, T32);
        cb_reserve_back(CB_STAT, n_stat);
        st.nr_arr += ng;
        wait_ge(S_NR_ARR, st.nr_arr);
        cb_push_back(CB_STAT, n_stat);
    }
    cb_point(CB_MR, A + NM_MR, n_stat, T32);
    cb_reserve_back(CB_MR, n_stat);
    wait_ge(S_NR_RDY, oi + 1);
    cb_push_back(CB_MR, n_stat);

    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 2)) {
    }
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    cb_push_back(CB_S16, s16_cnt);
}

// ------------------------------------------------------------------ OP_ATTN (4x Disjoint Linked KV Multicast!)
FW_HOT void run_attn_ncrisc(const VidOp& op, const Core& c, uint32_t A, NState& st) {
    uint32_t r = 0, h = 0;
    if (!attn_role(c.x, c.y, r, h)) {
        push_opd(0xFF, 0, 0, 0, 0, 0, A);
        return;
    }
    const uint32_t kv_mt = op.k_t;
    push_opd(OP_ATTN, op.flags, kv_mt, 0, kv_mt, 0, A);

    cb_point(CB_Q, A + AT_Q, 4, T16);
    cb_point(CB_K, A + AT_K, kv_mt * 4, T16);
    cb_point(CB_V, A + AT_V, kv_mt * 4, T16);
    cb_point(CB_MSK, A + AT_MSK, 1, T16);

    cb_reserve_back(CB_Q, 4);
    cb_reserve_back(CB_K, kv_mt * 4);
    cb_reserve_back(CB_V, kv_mt * 4);
    cb_reserve_back(CB_MSK, 1);

    const uint32_t q_arg = C_BUF0 + op.src_buf;
    const uint32_t k_arg = C_BUF0 + op.dst0_buf;
    const uint32_t v_arg = C_BUF0 + op.dst1_buf;
    const uint32_t ql1 = get_write_ptr(CB_Q);
    const uint32_t kl1 = get_write_ptr(CB_K);
    const uint32_t vl1 = get_write_ptr(CB_V);

    for (uint32_t d = 0; d < 4; ++d) rdp(q_arg, T16, r * 96 + h * 4 + d, ql1 + d * T16);
    rdp(C_MSK, T16, op.aux0, get_write_ptr(CB_MSK));

    ++st.kv_rdy;
    if (r == 0) {
        for (uint32_t kt = 0; kt < kv_mt; ++kt) {
            for (uint32_t d = 0; d < 4; ++d) {
                rdp(k_arg, T16, (op.dst0_r0 + kt) * 96 + h * 4 + d, kl1 + (kt * 4 + d) * T16);
                rdp(v_arg, T16, (op.dst1_r0 + kt) * 96 + h * 4 + d, vl1 + (kt * 4 + d) * T16);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, 4);
        cb_push_back(CB_K, kv_mt * 4);
        cb_push_back(CB_V, kv_mt * 4);
        cb_push_back(CB_MSK, 1);

        uint32_t rx0, ry0, rx1, ry1;
        if (c.y < 8) {
            const uint32_t ya = c.nocy[c.y], yb = c.nocy[c.y + 3];
            rx0 = rx1 = c.colx;
            ry0 = (ya < yb) ? ya : yb;
            ry1 = (ya < yb) ? yb : ya;
        } else {
            const uint32_t xa = c.nocx[c.x], xb = c.nocx[c.x + 3];
            rx0 = (xa < xb) ? xa : xb;
            rx1 = (xa < xb) ? xb : xa;
            ry0 = ry1 = c.rowy;
        }
        const uint32_t kv_bytes = kv_mt * 4 * T16;
        noc_async_write_multicast(kl1, mcast_addr(rx0, ry0, rx1, ry1, A + AT_K), kv_bytes, 3, true);
        noc_async_write_multicast(vl1, mcast_addr(rx0, ry0, rx1, ry1, A + AT_V), kv_bytes, 3, true);
        *s_ptr(S_SRC_KV) = st.kv_rdy;
        noc_semaphore_set_multicast(s_addr(S_SRC_KV), mcast_addr(rx0, ry0, rx1, ry1, s_addr(S_KV_RDY)), 3);
        noc_async_writes_flushed();
    } else {
        noc_async_read_barrier();
        cb_push_back(CB_Q, 4);
        cb_push_back(CB_MSK, 1);
        wait_ge(S_KV_RDY, st.kv_rdy);
        cb_push_back(CB_K, kv_mt * 4);
        cb_push_back(CB_V, kv_mt * 4);
    }
}

// ------------------------------------------------------------------ OP_INIT_X
FW_HOT void run_init_x_ncrisc(const VidOp& op, const Core& c, uint32_t A) {
    if (c.lin >= 96) {
        push_opd(0xFF, 0, 0, 0, 0, 0, A);
        return;
    }
    const uint32_t r = c.lin / 24;
    const uint32_t g = c.lin - r * 24;
    push_opd(OP_INIT_X, 0, 0, 4, 0, 0, A);
    cb_point(CB_X16, A + NM_X16, 4, T16);
    cb_reserve_back(CB_X16, 4);
    const uint32_t dst = get_write_ptr(CB_X16);
    for (uint32_t i = 0; i < 4; ++i) rdp(C_BUF0 + op.src_buf, T16, r * 96 + g * 4 + i, dst + i * T16);
    noc_async_read_barrier();
    cb_push_back(CB_X16, 4);
}

// ------------------------------------------------------------------ OP_COPY_CTX
FW_HOT void run_copy_ctx_ncrisc(const VidOp& op, const Core& c, uint32_t A) {
    push_opd(0xFF, 0, 0, 0, 0, 0, A);
    const auto acc_src = dram(C_BUF0 + op.src_buf, T16);
    const auto acc_dst = dram(C_BUF0 + op.dst0_buf, T16);
    for (uint32_t t = c.lin; t < 512; t += NCORES) {
        noc_async_read_page(t, acc_src, A);
        noc_async_read_barrier();
        noc_async_write_page(t, acc_dst, A);
        noc_async_write_barrier();
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);

    // Wait for BRISC to clear CB_SYNC
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    // Boot: load 4 constants + core_xy (256 B) + ALL NOPS VidOps into L1 CB_OPTAB in ONE batch!
    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    rdp(C_COREXY, 256, 0, cbase(CB_SYNC) + COREXY_OFF);
    const uint32_t optab_l1 = cbase(CB_OPTAB);
    const auto acc_optab = dram(C_OPTAB, sizeof(VidOp));
    for (uint32_t i = 0; i < NOPS; ++i) {
        noc_async_read_page(i, acc_optab, optab_l1 + i * sizeof(VidOp));
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    cb_push_back(CB_CONST, CST_N);

    // Notify BRISC that CB_OPTAB + COREXY are ready in L1 (S_NCDONE = 1)
    *s_ptr(S_NCDONE) = 1;
    asm volatile("fence" ::: "memory");

    const uint32_t A = cbase(CB_ARENA);
    const VidOp* ops = reinterpret_cast<const VidOp*>(optab_l1);
    NState st;

    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        const VidOp op = ops[oi];

        switch (op.kind) {
            case OP_COPY_CTX:
                run_copy_ctx_ncrisc(op, c, A);
                break;
            case OP_INIT_X:
                run_init_x_ncrisc(op, c, A);
                break;
            case OP_MM: {
                const bool dual = (op.m_t == 4);
                const bool single = (op.flags & MF_SINGLE) != 0;
                const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
                if (dual) {
                    if (c.y == WF0_Y || c.y == WF1_Y) {
                        push_opd(0xFF, 0, 0, 0, 0, 0, A);
                        const uint32_t grp = (c.y == WF1_Y) ? 1 : 0;
                        feed_weights_ncrisc(op, c, A, grp, true, st);
                    } else {
                        const uint32_t grp = (c.y >= 5) ? 1 : 0;
                        const uint32_t vc = (dual ? (1 - grp) : grp) * NCOL + c.x;
                        const uint32_t np = vcol_np(n_items, vc, 2 * NCOL);
                        push_opd(OP_MM, op.flags, op.k_t, np, 0, 0, A);
                        mm_compute_ncrisc(op, c, A, oi, true, st);
                    }
                } else {
                    if (c.y < op.m_t) {
                        const uint32_t np = vcol_np(n_items, c.x, NCOL);
                        push_opd(OP_MM, op.flags, op.k_t, np, 0, 0, A);
                        mm_compute_ncrisc(op, c, A, oi, false, st);
                    } else {
                        push_opd(0xFF, 0, 0, 0, 0, 0, A);
                        if (c.y == WF_Y) {
                            feed_weights_ncrisc(op, c, A, 0, false, st);
                        } else if (c.y == IF_Y && c.x < op.m_t) {
                            feed_inputs_single(op, c, A, oi);
                        }
                    }
                }
                break;
            }
            case OP_NORM:
                run_norm_ncrisc(op, c, A, oi, st);
                break;
            case OP_ATTN:
                run_attn_ncrisc(op, c, A, st);
                break;
            default:
                push_opd(0xFF, 0, 0, 0, 0, 0, A);
                break;
        }

        *s_ptr(S_NCDONE) = oi + 2;
        asm volatile("fence" ::: "memory");
        wait_ge(S_BRDONE, oi + 1);
    }
    push_opd(OP_DONE, 0, 0, 0, 0, 0, A);
}
