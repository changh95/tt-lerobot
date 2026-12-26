// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL_TP & LW_VIDEO_IMAGINE_TP) NCRISC (NoC 0) — Multi-Chip TP (TP=2 & TP=4):
//   - Per-vc Reverse-Order Pipelined AR Gather (fast np=4 columns FIRST, stragglers LAST!)
//   - 1-Pass L1-Resident FFN.2 on m_t <= 7 (Imagine -> 2x less B_HV DRAM & 0 credit stalls!)
//   - Fused Parallel norm_k || norm_q (NF_TP_RMS_QK) + Compact < 115 KiB ELF!
#include "api/dataflow/dataflow_api.h"
#include "lv_vid_tp_defs.hpp"
#include "lw_tp_fabric.hpp"

using namespace lw;
using namespace lvv_tp;

namespace {

constexpr uint32_t NOPS       = get_compile_time_arg_val(CT_NOPS);
constexpr uint32_t VBASE_IMG  = get_compile_time_arg_val(CT_VBASE_IMG);
constexpr uint32_t BPATCH_OFF = get_compile_time_arg_val(CT_BPATCH_OFF);
constexpr uint32_t BPOUT_OFF  = get_compile_time_arg_val(CT_BPOUT_OFF);
constexpr uint32_t WPATCH_OFF = get_compile_time_arg_val(CT_WPATCH_OFF);
constexpr uint32_t WPOUT_OFF  = get_compile_time_arg_val(CT_WPOUT_OFF);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
LW_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
    while (s_read(w) < v) {}
}

struct Core {
    uint32_t x, y, lin, wfx, wf0y, wf1y, hubx, huby, colx, rowy, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocx[12];
    uint32_t nocy[GRID_Y];
    uint32_t sender_k;
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
    bool is_sender() const { return sender_k < N_SENDERS; }
};

LW_OS void load_core(Core& c) {
    c.x = rta(R_X); c.y = rta(R_Y); c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX); c.wf0y = rta(R_WF0Y); c.wf1y = rta(R_WF1Y);
    c.hubx = rta(R_HUBX); c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX); c.rowy = rta(R_ROWY);
    c.rowx0 = rta(R_ROWX0); c.rowx1 = rta(R_ROWX1);
    c.gx0 = rta(R_GX0); c.gy0 = rta(R_GY0); c.gx1 = rta(R_GX1); c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < 12; ++i) c.nocx[i] = rta(R_NOCX0 + i);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
    c.sender_k = sender_k_of(c.x, c.y);
}

struct NState {
    uint32_t fbase = 0;
    uint32_t ibase[12] = {};
    uint32_t nr_arr = 0;
    uint32_t nr_rdy = 0;
    uint32_t oi = 0;
    uint32_t ar_seq = 0;
    uint32_t vc_rdy_tgt = 0;
    uint32_t stat_seq = 0;
    uint32_t tp_stat_rdy = 0;
    uint32_t tp_stat_back = 0;
    lw_tp_fab::VidArNcriscState ar_nst;
};

LW_OS void push_opd(
    uint32_t kind, uint32_t flags, uint32_t kt, uint32_t np,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t A, uint32_t slot = 0) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    d[OD_KIND]  = kind;  d[OD_FLAGS] = flags; d[OD_KT]    = kt; d[OD_NP]   = np;
    d[OD_ARG0]  = a0;    d[OD_ARG1]  = a1;    d[OD_ARG2]  = a2; d[OD_ARG3] = a3;
    d[OD_BASE]  = A;     d[OD_SLOT]  = slot;
    cb_push_back(CB_OPD, 1);
}

// ------------------------------------------------------------------ OP_MM
LW_NOINL void feed_weights_ncrisc(const VidOp& op, const Core& c, uint32_t A, uint32_t grp, NState& st) {
    const bool single = (op.flags & MF_SINGLE) != 0;
    const uint32_t col_w = single ? 1u : 2u;
    const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
    const uint32_t n_vcols = 2u * NCOL;
    const uint32_t vc = (1u - grp) * NCOL + c.x;
    const uint32_t np = vcol_np(n_items, vc, n_vcols);
    if (np == 0) return;
    const uint32_t p0 = vcol_p0(n_items, vc, n_vcols);
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const bool wbf16 = (op.flags & MF_WBF16) != 0;
    const uint32_t piece = mm_piece_of(op.k_t);
    const uint32_t nq = op.k_t / piece;
    const uint32_t pages = np * nq;
    const uint32_t pb = col_w * piece * (wbf16 ? T16 : T8);
    const uint32_t warena = cra(C_WA0 + op.w_arena_id);

    auto page_g = [&](uint32_t k) -> uint32_t {
        if (!largek) return p0 * nq + k;
        const uint32_t n_pass = mm_ffn2_passes(op.m_t);
        uint32_t rem = k;
        for (uint32_t p = 0; p < n_pass; ++p) {
            uint32_t g_lo = 0;
            const uint32_t g_cnt = mm_ffn2_gcnt(op.m_t, np, p, g_lo);
            const uint32_t p_pages = g_cnt * nq;
            if (rem < p_pages) {
                const uint32_t q = rem / g_cnt;
                const uint32_t j = rem - q * g_cnt;
                return q * n_items + (p0 + g_lo + j);
            }
            rem -= p_pages;
        }
        return 0;
    };

    auto issue = [&](uint32_t k) {
        if (k >= F_SLOTS) wait_ge(S_F_CONS, st.fbase + k - F_SLOTS + 1u);
        const uint32_t g = page_g(k);
        const uint32_t slot = g >> 3;
        const uint32_t bank = (g + slot) & 7u;
        noc_async_read_set_trid(1u + (k % F_DEPTH));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, warena + op.w_off + slot * pb),
            A + (k & (F_SLOTS - 1u)) * pb, pb);
    };

    const uint32_t init_d = (pages < F_DEPTH) ? pages : F_DEPTH;
    for (uint32_t k = 0; k < init_d; ++k) issue(k);

    uint32_t tr = 0;
    for (uint32_t j = 0; j < pages; ++j) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + tr)) {}
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        *s_ptr(S_F_PROD) = st.fbase + j + 1u;
        asm volatile("fence" ::: "memory");
        if (j + F_DEPTH < pages) issue(j + F_DEPTH);
        if (++tr == F_DEPTH) tr = 0;
    }
    noc_async_read_set_trid(0);
    st.fbase += pages;
}

LW_NOINL void mm_compute_ncrisc(const VidOp& op, const Core& c, uint32_t A, uint32_t oi, NState& st) {
    const uint32_t grp = (c.y >= 5u) ? 1u : 0u;
    const uint32_t r_slot = (c.y >= 5u) ? (c.y - 5u) : c.y;
    const uint32_t r_cnt = mm_r_cnt(op.m_t, r_slot);
    const bool single = (op.flags & MF_SINGLE) != 0;
    const uint32_t col_w = single ? 1u : 2u;
    const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
    const uint32_t vc = (1u - grp) * NCOL + c.x;
    const uint32_t np = vcol_np(n_items, vc, 2u * NCOL);
    const uint32_t p0 = vcol_p0(n_items, vc, 2u * NCOL);
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const bool wbf16 = (op.flags & MF_WBF16) != 0;
    const bool has_bias = (op.flags & MF_HAS_BIAS) != 0;
    const bool has_euler = (op.flags & MF_EULER) != 0;
    const bool has_res = (op.flags & (MF_RES_ADD | MF_RES_GATE | MF_EULER)) != 0;
    const bool res_fp32 = has_euler;
    const uint32_t res_cb = res_fp32 ? CB_S32 : CB_R16;
    const uint32_t res_tb = res_fp32 ? T32 : T16;
    const bool has_gate = (op.flags & MF_RES_GATE) != 0;
    const bool do_ar = (op.flags & MF_TP_AR) != 0;
    const uint32_t gate_arg = (op.flags & MF_STEPMOD_GATE) ? C_STEPMOD : C_VEC;
    const uint32_t res_arg = C_BUF0 + (has_euler ? op.dst0_buf : B_XV);
    const uint32_t res_nt = has_euler ? op.n_t : V_DT;
    const uint32_t piece = mm_piece_of(op.k_t);
    const uint32_t nq = op.k_t / piece;
    const uint32_t wcb = wbf16 ? CB_W16 : CB_W8;
    const uint32_t wt_bytes = wbf16 ? T16 : T8;
    const uint32_t w_slots = mm_w_slots(largek, wbf16, single);
    const uint32_t pt = col_w * piece;
    const uint32_t wpages = np * nq;
    const uint32_t fl = oi << 16;
    const uint32_t my_wfy = (grp == 0u) ? c.wf0y : c.wf1y;

    const auto acc_vec = dram(C_VEC, T16);
    const auto acc_gate = dram(gate_arg, T16);
    const auto acc_res = dram(res_arg, res_tb);

    // 1-pass L1-resident IN0 covers ALL Case A AND Case B (FFN.2) when m_t <= 7!
    const bool is_1pass_in0 = (!largek) || (op.m_t <= 7u);

    if (is_1pass_in0) {
        if (np == 0) return;
        const bool in0_bfp8 = largek || ((op.flags & MF_IN0_BFP8) != 0);
        const uint32_t icb = in0_bfp8 ? CB_IN08 : CB_IN0;
        const uint32_t itb = in0_bfp8 ? T8 : T16;
        const MmaLay L = largek
            ? MmaLay{MMB1_IN0, MMB1_W, MMB1_S16, MMB1_R16, MMB1_O16, MMB1_O16, MMB1_O16}
            : make_mma_lay(op.m_t, in0_bfp8);
        const uint32_t in_blk = r_cnt * piece;
        const uint32_t pb_in0 = in_blk * itb;

        cb_point(icb, A + L.in0, r_cnt * op.k_t, itb);
        cb_point(wcb, A + L.w, w_slots * pt, wt_bytes);

        uint32_t wc = (wpages < w_slots) ? wpages : w_slots;
        inc_w(c.wfx, my_wfy, S_W_RDY0 + r_slot, wc);

        const bool is_if = (c.x == 0u);
        const auto acc_in = dram(C_BUF0 + op.src_buf, itb);
        auto issue_q = [&](uint32_t q) {
            const uint32_t dst_q = A + L.in0 + q * pb_in0;
            noc_async_read_set_trid(1u + (q & 3u));
            for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                const uint32_t r = r_slot + ri * 4u;
                const uint32_t pg0 = (op.src_r0 + r) * op.k_t + q * piece;
                const uint32_t dst_ri = dst_q + ri * piece * itb;
                for (uint32_t k = 0; k < piece; ++k) {
                    const uint32_t kk = (k + r_slot * 2u) % piece;
                    noc_async_read_page(pg0 + kk, acc_in, dst_ri + kk * itb);
                }
            }
            noc_async_read_set_trid(0);
        };
        uint32_t q_sent = 0;
        if (is_if) {
            const uint32_t init_q = (nq < 4u) ? nq : 4u;
            for (uint32_t q = 0; q < init_q; ++q) issue_q(q);
        }

        auto poll_in0 = [&](uint32_t& ip) {
            if (is_if) {
                if (q_sent < nq && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (q_sent & 3u))) {
                    invalidate_l1_cache();
                    asm volatile("fence" ::: "memory");
                    const uint32_t dst_q = A + L.in0 + q_sent * pb_in0;
                    const uint32_t tag_v = fl + q_sent + 1u;
                    cb_push_back(icb, in_blk);
                    ++ip;
                    noc_async_write_multicast(
                        dst_q, mcast_addr(c.rowx0, c.rowy, c.rowx1, c.rowy, dst_q), pb_in0, NCOL - 1u, true);
                    *s_ptr(S_SRC_IN0) = tag_v;
                    asm volatile("fence" ::: "memory");
                    noc_semaphore_set_multicast(
                        s_addr(S_SRC_IN0), mcast_addr(c.rowx0, c.rowy, c.rowx1, c.rowy, s_addr(S_I0_VAL)), NCOL - 1u);
                    noc_async_writes_flushed();
                    if (q_sent + 4u < nq) issue_q(q_sent + 4u);
                    ++q_sent;
                }
            } else if (ip < nq && s_read(S_I0_VAL) >= fl + ip + 1u) {
                cb_push_back(icb, in_blk);
                ++ip;
            }
        };

        if (single) {
            const uint32_t s16_tot = ((has_bias ? 1u : 0u) + (has_gate ? 1u : 0u)) * np;
            const uint32_t s32_tot = has_res ? (r_cnt * np) : 0u;
            if (s16_tot > 0) cb_point(CB_S16, A + L.s16, s16_tot, T16);
            if (s32_tot > 0) cb_point(res_cb, A + L.s32, s32_tot, res_tb);

            bool side_done = (s16_tot == 0 && s32_tot == 0);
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
                            noc_async_read_page(op.vec1_off + p0 + j, acc_gate, dst16 + j * T16);
                    }
                }
                if (s32_tot > 0) {
                    cb_reserve_back(res_cb, s32_tot);
                    const uint32_t dstr = get_write_ptr(res_cb);
                    for (uint32_t j = 0; j < np; ++j) {
                        for (uint32_t ri = 0; ri < r_cnt; ++ri)
                            noc_async_read_page((r_slot + ri * 4u) * res_nt + p0 + j, acc_res, dstr + (j * r_cnt + ri) * res_tb);
                    }
                }
                noc_async_read_set_trid(0);
            }

            uint32_t ip = 0, wp = 0;
            while (ip < nq || wp < wpages || !side_done) {
                poll_in0(ip);
                if (wc < wpages && cb_free(wcb) >= (wc - wp + 1u) * pt) { inc_w(c.wfx, my_wfy, S_W_RDY0 + r_slot); ++wc; }
                if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1u) { cb_push_back(wcb, pt); ++wp; }
                if (!side_done && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 5)) {
                    invalidate_l1_cache(); asm volatile("" ::: "memory");
                    if (s16_tot > 0) cb_push_back(CB_S16, s16_tot);
                    if (s32_tot > 0) cb_push_back(res_cb, s32_tot);
                    side_done = true;
                }
            }
        } else {
            const uint32_t s16_n = (has_bias ? 2u : 0u) + (has_gate ? 2u : 0u);
            const uint32_t s16_cap = (op.m_t <= 7u) ? (2u * s16_n) : 4u;
            if (s16_n > 0) cb_point(CB_S16, A + L.s16, s16_cap, T16);
            if (has_res) cb_point(res_cb, A + L.s32, r_cnt * 2u, res_tb);

            uint32_t ip = 0, wp = 0, p_issued = 0, p_pushed = 0;
            if (s16_n == 0 && !has_res) p_issued = p_pushed = np;

            while (ip < nq || wp < wpages || p_pushed < np) {
                poll_in0(ip);
                if (wc < wpages && cb_free(wcb) >= (wc - wp + 1u) * pt) { inc_w(c.wfx, my_wfy, S_W_RDY0 + r_slot); ++wc; }
                if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1u) { cb_push_back(wcb, pt); ++wp; }
                if (p_pushed < p_issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 5)) {
                    invalidate_l1_cache(); asm volatile("" ::: "memory");
                    if (s16_n > 0) cb_push_back(CB_S16, s16_n);
                    if (has_res) cb_push_back(res_cb, r_cnt * 2u);
                    ++p_pushed;
                }
                if (p_issued == p_pushed && p_issued < np &&
                    (s16_n == 0 || cb_free(CB_S16) >= s16_n) && (!has_res || cb_free(res_cb) >= r_cnt * 2u)) {
                    const uint32_t c0 = 2u * (p0 + p_issued);
                    noc_async_read_set_trid(5);
                    if (s16_n > 0) {
                        cb_reserve_back(CB_S16, s16_n);
                        uint32_t dst16 = get_write_ptr(CB_S16);
                        if (has_bias) {
                            noc_async_read_page(op.vec0_off + c0 + 0u, acc_vec, dst16);
                            noc_async_read_page(op.vec0_off + c0 + 1u, acc_vec, dst16 + T16);
                            dst16 += 2u * T16;
                        }
                        if (has_gate) {
                            noc_async_read_page(op.vec1_off + c0 + 0u, acc_gate, dst16);
                            noc_async_read_page(op.vec1_off + c0 + 1u, acc_gate, dst16 + T16);
                        }
                    }
                    if (has_res) {
                        cb_reserve_back(res_cb, r_cnt * 2u);
                        const uint32_t dstr = get_write_ptr(res_cb);
                        for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                            const uint32_t r = r_slot + ri * 4u;
                            noc_async_read_page(r * res_nt + c0 + 0u, acc_res, dstr + (ri * 2u + 0u) * res_tb);
                            noc_async_read_page(r * res_nt + c0 + 1u, acc_res, dstr + (ri * 2u + 1u) * res_tb);
                        }
                    }
                    noc_async_read_set_trid(0);
                    ++p_issued;
                }
            }
        }
    } else {
        // Streaming Case B: FFN.2 on m_t == 13 (Clean Prefill only!)
        const uint32_t in_slots = mm_in0_slots(op.m_t);
        const uint32_t n_pass = mm_ffn2_passes(op.m_t);
        const uint32_t in_blk = r_cnt * piece;
        const uint32_t pb_in0 = in_blk * T8;
        const uint32_t tot_q = n_pass * nq;

        cb_point(CB_IN08, A + MMB_IN0, in_slots * in_blk, T8);
        cb_point(wcb, A + MMB_W, w_slots * pt, wt_bytes);
        cb_point(CB_S16, A + MMB_S16, 2u * np, T16);
        cb_point(CB_R16, A + MMB_R16, r_cnt * np, T16);

        uint32_t wc = (wpages < w_slots) ? wpages : w_slots;
        inc_w(c.wfx, my_wfy, S_W_RDY0 + r_slot, wc);

        cb_reserve_back(CB_S16, 2u * np);
        cb_reserve_back(CB_R16, r_cnt * np);
        const uint32_t b_l1 = get_write_ptr(CB_S16), g_l1 = b_l1 + np * T16, r_l1 = get_write_ptr(CB_R16);
        noc_async_read_set_trid(5);
        for (uint32_t j = 0; j < np; ++j) {
            noc_async_read_page(op.vec0_off + p0 + j, acc_vec, b_l1 + j * T16);
            noc_async_read_page(op.vec1_off + p0 + j, acc_gate, g_l1 + j * T16);
            for (uint32_t ri = 0; ri < r_cnt; ++ri)
                noc_async_read_page((r_slot + ri * 4u) * V_DT + p0 + j, acc_res, r_l1 + (j * r_cnt + ri) * T16);
        }
        noc_async_read_set_trid(0);
        bool side_done = false;

        const bool is_if = (c.x == 0u);
        const uint32_t max_d = 2u;
        const auto acc_in = dram(C_BUF0 + op.src_buf, T8);
        auto issue_step = [&](uint32_t step) {
            const uint32_t q = step % nq;
            const uint32_t dst_q = A + MMB_IN0 + (step & (in_slots - 1u)) * pb_in0;
            noc_async_read_set_trid(1u + (step & (max_d - 1u)));
            for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                const uint32_t pg0 = (op.src_r0 + r_slot + ri * 4u) * op.k_t + q * piece;
                const uint32_t dst_ri = dst_q + ri * piece * T8;
                for (uint32_t k = 0; k < piece; ++k) {
                    const uint32_t kk = (k + r_slot * 2u) & 15u;
                    noc_async_read_page(pg0 + kk, acc_in, dst_ri + kk * T8);
                }
            }
            noc_async_read_set_trid(0);
        };
        uint32_t q_issued = 0, q_sent = 0;
        if (is_if) {
            const uint32_t init_d = (tot_q < max_d) ? tot_q : max_d;
            for (uint32_t s = 0; s < init_d; ++s) { issue_step(s); ++q_issued; }
        }

        const uint32_t if_x = c.nocx[0];
        uint32_t ic = 0, ip = 0, wp = 0;
        if (!is_if) { ic = (tot_q < in_slots) ? tot_q : in_slots; inc_w(if_x, c.rowy, S_I0_RDY0 + c.x, ic); }

        while (ip < tot_q || wp < wpages || !side_done) {
            if (is_if) {
                if (q_issued < tot_q && (q_issued - q_sent) < max_d && cb_free(CB_IN08) >= (q_issued - ip + 1u) * in_blk) {
                    issue_step(q_issued); ++q_issued;
                }
                if (q_sent < q_issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + (q_sent & (max_d - 1u)))) {
                    bool all_rdy = true;
                    for (uint32_t cx = 1u; cx < NCOL; ++cx) {
                        if (s_read(S_I0_RDY0 + cx) < st.ibase[cx] + q_sent + 1u) { all_rdy = false; break; }
                    }
                    if (all_rdy) {
                        invalidate_l1_cache(); asm volatile("fence" ::: "memory");
                        const uint32_t dst_q = A + MMB_IN0 + (q_sent & (in_slots - 1u)) * pb_in0;
                        const uint32_t tag_v = fl + q_sent + 1u;
                        cb_push_back(CB_IN08, in_blk); ++ip;
                        noc_async_write_multicast(dst_q, mcast_addr(c.rowx0, c.rowy, c.rowx1, c.rowy, dst_q), pb_in0, NCOL - 1u, true);
                        *s_ptr(S_SRC_I0) = tag_v; asm volatile("fence" ::: "memory");
                        noc_semaphore_set_multicast(s_addr(S_SRC_I0), mcast_addr(c.rowx0, c.rowy, c.rowx1, c.rowy, s_addr(S_I0_VAL)), NCOL - 1u);
                        noc_async_writes_flushed();
                        ++q_sent;
                    }
                }
            } else {
                if (ic < tot_q && cb_free(CB_IN08) >= (ic - ip + 1u) * in_blk) { inc_w(if_x, c.rowy, S_I0_RDY0 + c.x); ++ic; }
                if (ip < ic && s_read(S_I0_VAL) >= fl + ip + 1u) { cb_push_back(CB_IN08, in_blk); ++ip; }
            }
            if (wc < wpages && cb_free(wcb) >= (wc - wp + 1u) * pt) { inc_w(c.wfx, my_wfy, S_W_RDY0 + r_slot); ++wc; }
            if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1u) { cb_push_back(wcb, pt); ++wp; }
            if (!side_done && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 5)) {
                invalidate_l1_cache(); asm volatile("" ::: "memory");
                cb_push_back(CB_S16, 2u * np); cb_push_back(CB_R16, r_cnt * np);
                side_done = true;
            }
        }
        if (is_if) { for (uint32_t cx = 1u; cx < NCOL; ++cx) st.ibase[cx] += tot_q; }
    }

    if (do_ar) {
        const uint32_t ar_slot = st.ar_seq & 1u;
        const uint32_t n_out = r_cnt * np;
        constexpr uint32_t PEER_TILES = (TP_SIZE - 1u) * AR_CORE_TILES;
        wait_ge(S_AR_GO, st.ar_seq);
        while (cb_free(CB_IN08) < get_local_cb_interface(CB_IN08).fifo_num_pages) {}
        cb_point(CB_IN08, A + AR_LOCAL_OFF, n_out, T8);
        cb_point(CB_PEER, A + AR_PEER_BASE + ar_slot * (TP_SIZE - 1u) * AR_CORE_BYTES, PEER_TILES, T8);
        cb_reserve_back(CB_IN08, n_out); cb_reserve_back(CB_PEER, PEER_TILES);
        cb_push_back(CB_IN08, n_out); cb_push_back(CB_PEER, PEER_TILES);
    }
}

// ------------------------------------------------------------------ OP_NORM (+ NF_TP_RMS + Fused NF_TP_RMS_QK!)
LW_OS void run_norm_ncrisc(const VidOp& op, const Core& c, uint32_t A, NState& st) {
    const bool is_tp_rms = (op.flags & NF_TP_RMS) != 0;
    const bool is_qk = (op.flags & NF_TP_RMS_QK) != 0;
    const uint32_t n_qk = is_qk ? 2u : 1u;
    uint32_t stat_slot = 0u;
    if (is_tp_rms) {
        ++st.stat_seq;
        stat_slot = st.stat_seq & 1u;
    }

    const uint32_t ng = op.aux0, tg = op.aux1;
    const uint32_t tot_ng = n_qk * ng;
    const bool row_map = (op.m_t <= 10u && tot_ng <= NCOL);
    uint32_t r = 0, g = 0;
    bool active = false, is_q = false;
    if (row_map) {
        active = (c.y < op.m_t && c.x < tot_ng);
        is_q = is_qk && (c.x >= ng);
        r = c.y;
        g = is_q ? (c.x - ng) : c.x;
    } else {
        const uint32_t half_c = op.m_t * ng;
        active = (c.lin < n_qk * half_c);
        is_q = is_qk && (c.lin >= half_c);
        const uint32_t idx = is_q ? (c.lin - half_c) : c.lin;
        r = idx / ng;
        g = idx - r * ng;
    }

    if (!active) {
        if (is_tp_rms && c.is_hub()) {
            push_opd(OP_NORM_HUB, op.flags, op.k_t, op.m_t, n_qk, 0, 0, 0, A, stat_slot);
            constexpr uint32_t N_STAT_S = (TP_SIZE == 2u) ? 1u : 2u;
            st.tp_stat_rdy += n_qk * N_STAT_S;
            wait_ge(S_TP_STAT_RDY, st.tp_stat_rdy);
            const uint32_t peer_base = A + HUB_STAT_PEER_K + stat_slot * (TP_SIZE - 1u) * T32;
            cb_point(CB_STAT, A + HUB_STAT_LOCAL, n_qk, T32);
            cb_point(CB_MR, peer_base, (TP_SIZE - 1u), T32);
            cb_reserve_back(CB_STAT, n_qk);
            cb_reserve_back(CB_MR, TP_SIZE - 1u);
            cb_push_back(CB_STAT, n_qk);
            cb_push_back(CB_MR, TP_SIZE - 1u);
            if (is_qk) {
                const uint32_t peer_q = A + HUB_STAT_PEER_Q + stat_slot * (TP_SIZE - 1u) * T32;
                cb_point(CB_X32, peer_q, TP_SIZE - 1u, T32);
                cb_reserve_back(CB_X32, TP_SIZE - 1u);
                cb_push_back(CB_X32, TP_SIZE - 1u);
            }
        } else {
            push_opd(0xFF, 0, 0, 0, 0, 0, 0, 0, A);
        }
        return;
    }

    const bool is_rms = (op.flags & NF_RMS) != 0;
    const bool is_rope = (op.flags & NF_ROPE) != 0;
    const bool in_fp32 = (op.flags & NF_IN_FP32) != 0;
    const bool is_aff = (op.flags & NF_AFFINE) != 0;
    const uint32_t vec_arg = (op.flags & NF_STEPMOD) ? C_STEPMOD : C_VEC;
    const bool is_leader = (g == 0);
    const uint32_t c0 = g * tg;
    const uint32_t n_stat = is_rms ? 1u : 2u;
    // In fused QK mode, Q outputs bf16 (clear NF_OUT_BFP8)!
    const uint32_t eff_flags = is_q ? (op.flags & ~NF_OUT_BFP8) : op.flags;

    push_opd(OP_NORM, eff_flags, op.k_t, tg, is_leader ? 1u : 0u, ng, 0, 0, A, stat_slot);

    const uint32_t src_arg = C_BUF0 + (is_q ? op.dst1_buf : op.src_buf);
    const uint32_t vec0 = is_q ? op.vec1_off : op.vec0_off;
    const uint32_t stag = (r * 3u + g * 5u) % tg;
    noc_async_read_set_trid(1);
    if (in_fp32) {
        cb_point(CB_X32, A + NM_X32, tg, T32);
        cb_reserve_back(CB_X32, tg);
        const uint32_t dst = get_write_ptr(CB_X32);
        const auto acc_x = dram(src_arg, T32);
        for (uint32_t i = 0; i < tg; ++i) {
            const uint32_t ii = (i + stag) % tg;
            noc_async_read_page((op.src_r0 + r) * op.k_t + c0 + ii, acc_x, dst + ii * T32);
        }
    } else {
        cb_point(CB_X16, A + NM_X16, tg, T16);
        cb_reserve_back(CB_X16, tg);
        const uint32_t dst = get_write_ptr(CB_X16);
        const auto acc_x = dram(src_arg, T16);
        for (uint32_t i = 0; i < tg; ++i) {
            const uint32_t ii = (i + stag) % tg;
            noc_async_read_page((op.src_r0 + r) * op.k_t + c0 + ii, acc_x, dst + ii * T16);
        }
    }

    const uint32_t s16_cnt = tg + (is_aff ? tg : 0u) + (is_rope ? 4u : 0u);
    cb_point(CB_S16, A + NM_S16, s16_cnt, T16);
    cb_reserve_back(CB_S16, s16_cnt);
    uint32_t sdst = get_write_ptr(CB_S16);
    const auto acc_v = dram(vec_arg, T16);
    noc_async_read_set_trid(2);
    for (uint32_t i = 0; i < tg; ++i) {
        const uint32_t ii = (i + stag) % tg;
        noc_async_read_page(vec0 + c0 + ii, acc_v, sdst + ii * T16);
    }
    sdst += tg * T16;
    if (is_aff) {
        for (uint32_t i = 0; i < tg; ++i) {
            const uint32_t ii = (i + stag) % tg;
            noc_async_read_page(op.vec1_off + c0 + ii, acc_v, sdst + ii * T16);
        }
        sdst += tg * T16;
    }
    if (is_rope) {
        const bool is_fut = (op.flags & NF_ROPE_FUT) != 0;
        const auto acc_rp = dram(is_fut ? C_ROPE_FUT : C_ROPE_CLEAN, T16);
        const uint32_t sin_off = is_fut ? (FUTURE_MT * 2u) : (CLEAN_MT * 2u);
        noc_async_read_page(r * 2u + 0u, acc_rp, sdst + 0u * T16);
        noc_async_read_page(r * 2u + 1u, acc_rp, sdst + 1u * T16);
        noc_async_read_page(sin_off + r * 2u + 0u, acc_rp, sdst + 2u * T16);
        noc_async_read_page(sin_off + r * 2u + 1u, acc_rp, sdst + 3u * T16);
    }
    noc_async_read_set_trid(0);

    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1)) {}
    invalidate_l1_cache(); asm volatile("" ::: "memory");
    if (in_fp32) cb_push_back(CB_X32, tg); else cb_push_back(CB_X16, tg);

    if (is_leader) {
        cb_point(CB_STAT, A + NM_STAT, n_stat, T32);
        cb_reserve_back(CB_STAT, n_stat);
        st.nr_arr += ng;
        wait_ge(S_NR_ARR, st.nr_arr);
        cb_push_back(CB_STAT, n_stat);

        if (is_tp_rms) {
            ++st.tp_stat_back;
            wait_ge(S_TP_STAT_BACK, st.tp_stat_back);
            while (cb_free(CB_STAT) < 1u) {}
            cb_point(CB_STAT, A + NM_STAT + T32, 1, T32);
            cb_reserve_back(CB_STAT, 1);
            cb_push_back(CB_STAT, 1);
        }
    }
    cb_point(CB_MR, A + NM_MR, n_stat, T32);
    cb_reserve_back(CB_MR, n_stat);
    if (row_map) {
        wait_ge(S_NR_RDY_MC, st.oi + 1u);
    } else {
        st.nr_rdy += 1u;
        wait_ge(S_NR_RDY, st.nr_rdy);
    }
    cb_push_back(CB_MR, n_stat);

    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 2)) {}
    invalidate_l1_cache(); asm volatile("" ::: "memory");
    cb_push_back(CB_S16, s16_cnt);
}

// ------------------------------------------------------------------ OP_ATTN
LW_OS void run_attn_ncrisc(const VidOp& op, const Core& c, uint32_t A) {
    const uint32_t nr = 7u;
    bool is_vert = false;
    uint32_t r_slot = 0, n_heads_me = 0, h_base = 0;
    if (c.y < nr && c.x < H_TP) {
        is_vert = true; r_slot = c.y; h_base = c.x; n_heads_me = 1u;
    } else if constexpr (H_TP > NCOL) {
        if (c.y == 7u && c.x < nr) { is_vert = false; r_slot = c.x; h_base = NCOL; n_heads_me = 1u; }
    }
    const uint32_t r_cnt = (r_slot + 7u < op.m_t) ? 2u : 1u;
    const uint32_t kv_mt = op.k_t, d_stride = op.n_t;
    push_opd(OP_ATTN, op.flags, kv_mt, 0, r_cnt, kv_mt, n_heads_me, 0, A);
    if (n_heads_me == 0) return;

    cb_point(CB_Q, A + AT_Q, r_cnt * 4u, T16);
    cb_point(CB_K, A + AT_K, kv_mt * 4u, T8);
    cb_point(CB_V, A + AT_V, kv_mt * 4u, T8);
    cb_point(CB_MSK, A + AT_MSK, r_cnt * kv_mt, T16);

    const auto acc_q = dram(C_BUF0 + op.src_buf, T16);
    const auto acc_k = dram(C_BUF0 + op.dst0_buf, T8);
    const auto acc_v = dram(C_BUF0 + op.dst1_buf, T8);
    const auto acc_m = dram((op.aux0 == 0) ? C_MSK_CROSS : ((op.aux0 == 1) ? C_MSK_CLEAN : C_MSK_FUT), T16);

    uint32_t mx0, my0, mx1, my1;
    if (is_vert) {
        const uint32_t ya = c.nocy[0], yb = c.nocy[nr - 1u];
        mx0 = mx1 = c.colx; my0 = (ya < yb) ? ya : yb; my1 = (ya < yb) ? yb : ya;
    } else {
        const uint32_t xa = c.nocx[0], xb = c.nocx[nr - 1u];
        mx0 = (xa < xb) ? xa : xb; mx1 = (xa < xb) ? xb : xa; my0 = my1 = c.rowy;
    }
    const bool is_k_ldr = (r_slot == 0u), is_v_ldr = (r_slot == 1u);
    const uint32_t kv_bytes = kv_mt * 4u * T8, h = h_base;

    cb_reserve_back(CB_Q, r_cnt * 4u); cb_reserve_back(CB_MSK, r_cnt * kv_mt);
    cb_reserve_back(CB_K, kv_mt * 4u); cb_reserve_back(CB_V, kv_mt * 4u);
    const uint32_t ql1 = get_write_ptr(CB_Q), ml1 = get_write_ptr(CB_MSK);
    const uint32_t kl1 = get_write_ptr(CB_K), vl1 = get_write_ptr(CB_V);

    noc_async_read_set_trid(1);
    for (uint32_t ri = 0; ri < r_cnt; ++ri) {
        const uint32_t r = r_slot + ri * 7u;
        for (uint32_t d = 0; d < 4u; ++d) noc_async_read_page(r * d_stride + h * 4u + d, acc_q, ql1 + (ri * 4u + d) * T16);
        for (uint32_t kt = 0; kt < kv_mt; ++kt)
            noc_async_read_page((op.aux0 == 0) ? kt : (r * kv_mt + kt), acc_m, ml1 + (ri * kv_mt + kt) * T16);
    }
    if (is_k_ldr || is_v_ldr) {
        noc_async_read_set_trid(2);
        const auto& acc_kv = is_k_ldr ? acc_k : acc_v;
        const uint32_t r0_kv = is_k_ldr ? op.dst0_r0 : op.dst1_r0;
        const uint32_t dst_kv = is_k_ldr ? kl1 : vl1;
        for (uint32_t kt = 0; kt < kv_mt; ++kt) {
            const uint32_t kti = (kt + h) % kv_mt;
            const uint32_t pg0 = (r0_kv + kti) * d_stride + h * 4u;
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t di = (d + (h & 3u)) & 3u;
                noc_async_read_page(pg0 + di, acc_kv, dst_kv + (kti * 4u + di) * T8);
            }
        }
    }
    noc_async_read_set_trid(0);

    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1)) {}
    invalidate_l1_cache(); asm volatile("" ::: "memory");
    cb_push_back(CB_Q, r_cnt * 4u); cb_push_back(CB_MSK, r_cnt * kv_mt);

    if (is_k_ldr || is_v_ldr) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 2)) {}
        invalidate_l1_cache(); asm volatile("fence" ::: "memory");
        const uint32_t src_kv = is_k_ldr ? kl1 : vl1;
        const uint32_t sw = is_k_ldr ? S_SRC_K : S_SRC_V;
        const uint32_t fw = is_k_ldr ? S_KV_K : S_KV_V;
        noc_async_write_multicast(src_kv, mcast_addr(mx0, my0, mx1, my1, src_kv), kv_bytes, nr - 1u, true);
        noc_async_write_barrier();
        *s_ptr(sw) = 1u; asm volatile("fence" ::: "memory");
        noc_semaphore_set_multicast(s_addr(sw), mcast_addr(mx0, my0, mx1, my1, s_addr(fw)), nr - 1u);
        noc_async_writes_flushed();
        if (is_k_ldr) { cb_push_back(CB_K, kv_mt * 4u); wait_ge(S_KV_V, 1u); cb_push_back(CB_V, kv_mt * 4u); }
        else          { wait_ge(S_KV_K, 1u); cb_push_back(CB_K, kv_mt * 4u); cb_push_back(CB_V, kv_mt * 4u); }
    } else {
        wait_ge(S_KV_K, 1u); cb_push_back(CB_K, kv_mt * 4u);
        wait_ge(S_KV_V, 1u); cb_push_back(CB_V, kv_mt * 4u);
    }
}

LW_OS void run_cast_ncrisc(const VidOp& op, const Core& c, uint32_t A, bool to_fp32) {
    const uint32_t total = op.m_t * op.n_t;
    uint32_t n = 0;
    for (uint32_t t = c.lin; t < total; t += NCORES) ++n;
    push_opd(to_fp32 ? OP_CAST_16_32 : OP_CAST_32_16, 0, 0, n, 0, 0, 0, 0, A);
    if (n == 0) return;
    const uint32_t cb = to_fp32 ? CB_X16 : CB_X32;
    const uint32_t off = to_fp32 ? NM_X16 : NM_X32;
    const uint32_t tb = to_fp32 ? T16 : T32;
    cb_point(cb, A + off, n, tb);
    cb_reserve_back(cb, n);
    const uint32_t dst = get_write_ptr(cb);
    uint32_t idx = 0;
    for (uint32_t t = c.lin; t < total; t += NCORES, ++idx) rdp(C_BUF0 + op.src_buf, tb, t, dst + idx * tb);
    noc_async_read_barrier();
    cb_push_back(cb, n);
}

LW_OS void run_copy_ncrisc(const VidOp& op, const Core& c, uint32_t A, uint32_t tbytes) {
    push_opd(0xFF, 0, 0, 0, 0, 0, 0, 0, A);
    const uint32_t total = op.m_t * op.n_t;
    const auto acc_src = dram(C_BUF0 + op.src_buf, tbytes);
    const auto acc_dst = dram(C_BUF0 + op.dst0_buf, tbytes);
    uint32_t t = c.lin;
    while (t < total) {
        uint32_t n = 0; uint32_t pgs[8];
        while (n < 8u && t < total) { pgs[n] = t; noc_async_read_page(t, acc_src, A + n * tbytes); t += NCORES; ++n; }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; ++i) noc_async_write_page(pgs[i], acc_dst, A + i * tbytes);
        noc_async_write_barrier();
    }
}

LW_OS void exec_op(const VidOp& op, const Core& c, uint32_t A, NState& st) {
    const uint32_t oi = st.oi;
    if constexpr (LW_IS_IMAGINE != 0) {
        *reinterpret_cast<VidOp*>(cbase(CB_SYNC) + CUROP_OFF) = op;
        *s_ptr(S_NCDONE) = 2u * oi + 1u;
        asm volatile("fence" ::: "memory");
    }

    switch (op.kind) {
        case OP_COPY_CTX:   run_copy_ncrisc(op, c, A, T16); break;
        case OP_COPY_32:    run_copy_ncrisc(op, c, A, T32); break;
        case OP_CAST_16_32: run_cast_ncrisc(op, c, A, true); break;
        case OP_CAST_32_16: run_cast_ncrisc(op, c, A, false); break;
        case OP_MM: {
            const bool do_ar = (op.flags & MF_TP_AR) != 0;
            if (do_ar) ++st.ar_seq;
            const uint32_t ar_slot = st.ar_seq & 1u;
            if (c.y == WF0_Y || c.y == WF1_Y) {
                push_opd(0xFF, 0, 0, 0, 0, 0, 0, 0, A);
                const uint32_t grp = (c.y == WF1_Y) ? 1u : 0u;
                feed_weights_ncrisc(op, c, A, grp, st);
                if (do_ar && c.is_sender()) {
                    const uint32_t n_rows = (op.m_t < 4u) ? op.m_t : 4u;
                    st.vc_rdy_tgt += n_rows;
                    lw_tp_fab::vid_ar_ncrisc_gather_pipelined<NCOL>(
                        st.ar_nst, op.m_t, A + AR_LOCAL_OFF, A + AR_STAGE_OFF,
                        c.nocx, c.nocy, s_ptr(S_AR_PROD), s_ptr(S_AR_CONS),
                        s_ptr(S_AR_VC0), STRIDE >> 2, st.vc_rdy_tgt);
                }
            } else {
                const uint32_t grp = (c.y >= 5u) ? 1u : 0u;
                const uint32_t r_slot = (c.y >= 5u) ? (c.y - 5u) : c.y;
                const uint32_t r_cnt = mm_r_cnt(op.m_t, r_slot);
                if (r_cnt == 0) {
                    push_opd(0xFF, 0, 0, 0, 0, 0, 0, 0, A);
                } else {
                    const bool single = (op.flags & MF_SINGLE) != 0;
                    const uint32_t n_items = single ? op.n_t : (op.n_t >> 1);
                    const uint32_t vc = (1u - grp) * NCOL + c.x;
                    const uint32_t np = vcol_np(n_items, vc, 2u * NCOL);
                    const uint32_t p0 = vcol_p0(n_items, vc, 2u * NCOL);
                    const uint32_t a1 = (op.flags & MF_EULER)
                        ? op.aux2
                        : ((op.flags & MF_LAST_BFP8) ? (op.n_t - op.split_nt) : 0xFFFFu);
                    push_opd(OP_MM, op.flags, op.k_t, np, r_cnt, a1, p0, op.m_t, A, ar_slot);
                    mm_compute_ncrisc(op, c, A, oi, st);
                }
            }
            break;
        }
        case OP_NORM: run_norm_ncrisc(op, c, A, st); break;
        case OP_ATTN:
            run_attn_ncrisc(op, c, A);
            *s_ptr(S_KV_K) = 0; *s_ptr(S_KV_V) = 0;
            break;
        default:
            push_opd(0xFF, 0, 0, 0, 0, 0, 0, 0, A);
            break;
    }

    if constexpr (LW_IS_IMAGINE != 0) *s_ptr(S_NCDONE) = 2u * oi + 2u;
    else                              *s_ptr(S_NCDONE) = oi + 2u;
    asm volatile("fence" ::: "memory");
    wait_ge(S_BRDONE, oi + 1u);
    ++st.oi;
}

LW_OS void run_imagine_loop(const Core& c, uint32_t A, NState& st) {
    const volatile tt_l1_ptr uint32_t* ctrl =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + CTRL_OFF);
    const uint32_t imagine_steps = ctrl[0];

    auto mk = [](uint32_t kind, uint32_t flags = 0, uint32_t m_t = 0, uint32_t k_t = 0, uint32_t n_t = 0,
                 uint32_t src_buf = 0, uint32_t dst0_buf = 0, uint32_t dst1_buf = 0, uint32_t dst2_buf = 0,
                 uint32_t dst0_r0 = 0, uint32_t dst1_r0 = 0, uint32_t dst2_r0 = 0, uint32_t split_nt = 0,
                 uint32_t w_arena_id = 0, uint32_t w_off = 0, uint32_t vec0_off = 0, uint32_t vec1_off = 0,
                 uint32_t src_r0 = 0, uint32_t aux0 = 0, uint32_t aux1 = 0, uint32_t aux2 = 0) {
        VidOp o{};
        o.kind = kind; o.flags = flags; o.m_t = m_t; o.k_t = k_t; o.n_t = n_t;
        o.src_buf = src_buf; o.dst0_buf = dst0_buf; o.dst1_buf = dst1_buf; o.dst2_buf = dst2_buf;
        o.dst0_r0 = dst0_r0; o.dst1_r0 = dst1_r0; o.dst2_r0 = dst2_r0; o.split_nt = split_nt;
        o.w_arena_id = w_arena_id; o.w_off = w_off; o.vec0_off = vec0_off; o.vec1_off = vec1_off;
        o.src_r0 = src_r0; o.aux0 = aux0; o.aux1 = aux1; o.aux2 = aux2;
        return o;
    };

    exec_op(mk(OP_COPY_32, 0, FUTURE_MT, 0, V_PT, B_FNOISE, B_XT), c, A, st);

    for (uint32_t s = 0; s <= imagine_steps; ++s) {
        const bool is_cache = (s == imagine_steps);
        const uint32_t sbase = s * MOD_STEP_STRIDE * V_DT;

        exec_op(mk(OP_CAST_32_16, 0, FUTURE_MT, 0, V_PT, B_XT, B_XT16), c, A, st);
        exec_op(mk(OP_MM, MF_WBF16 | MF_HAS_BIAS, FUTURE_MT, V_PT, V_DT,
                   B_XT16, B_XV, 0, 0, 0, 0, 0, 0, 30, WPATCH_OFF, BPATCH_OFF), c, A, st);

        for (uint32_t l = 0; l < V_LAYERS; ++l) {
            const uint32_t vb = VBASE_IMG + l * IV_STRIDE;
            const uint32_t mb = sbase + l * 6 * V_DT;
            const uint32_t kv_r0 = l * TOTAL_KV_MT;
            const uint32_t fut_r0 = kv_r0 + CLEAN_MT;
            const uint32_t vc_r0 = l * CTX_MT;

            exec_op(mk(OP_NORM, NF_AFFINE | NF_STEPMOD | NF_OUT_BFP8, FUTURE_MT, V_DT, V_DT,
                       B_XV, B_XNV, 0, 0, 0, 0, 0, 0, 0, 0, mb + 0 * V_DT, mb + 1 * V_DT, 0, 12, 8), c, A, st);
            exec_op(mk(OP_MM, MF_IN0_BFP8 | MF_HAS_BIAS | MF_LAST_BFP8, FUTURE_MT, V_DT, 3 * D_TP, B_XNV,
                       B_QV, B_KTMP, B_VV_ALL, 0, 0, fut_r0, D_TP,
                       l, LOFF_SA_QKV, vb + IV_SA_QKV_B), c, A, st);

            if (is_cache && l == V_LAYERS - 1) {
                exec_op(mk(OP_NORM, NF_RMS | NF_ROPE | NF_ROPE_FUT | NF_OUT_BFP8 | NF_TP_RMS, FUTURE_MT, D_TP, D_TP,
                           B_KTMP, B_KV_ALL, 0, 0, fut_r0, 0, 0, 0, 0, 0, vb + IV_SA_NK, 0, 0, RMS_NG, RMS_TG), c, A, st);
                break;
            }

            // Fused parallel norm_k (link 0) || norm_q (link 1) across 84 cores (IMG_QK_NG=6, 2 heads/core)!
            exec_op(mk(OP_NORM, NF_RMS | NF_ROPE | NF_ROPE_FUT | NF_OUT_BFP8 | NF_TP_RMS | NF_TP_RMS_QK,
                       FUTURE_MT, D_TP, D_TP,
                       B_KTMP, B_KV_ALL, B_QV, B_QV, fut_r0, 0, 0, 0, 0, 0,
                       vb + IV_SA_NK, vb + IV_SA_NQ, 0, IMG_QK_NG, IMG_QK_TG), c, A, st);
            exec_op(mk(OP_ATTN, 0, FUTURE_MT, TOTAL_KV_MT, D_TP, B_QV, B_KV_ALL, B_VV_ALL, B_CTXV,
                       kv_r0, kv_r0, 0, 0, 0, 0, 0, 0, 0, 2), c, A, st);
            exec_op(mk(OP_MM, MF_IN0_BFP8 | MF_SINGLE | MF_HAS_BIAS | MF_RES_GATE | MF_STEPMOD_GATE | MF_TP_AR,
                       FUTURE_MT, D_TP, V_DT,
                       B_CTXV, B_XV, 0, 0, 0, 0, 0, 0, l, LOFF_SA_O, vb + IV_SA_O_B, mb + 2 * V_DT), c, A, st);
            exec_op(mk(OP_NORM, NF_AFFINE | NF_OUT_BFP8, FUTURE_MT, V_DT, V_DT,
                       B_XV, B_XNV, 0, 0, 0, 0, 0, 0, 0, 0, vb + IV_N2_W, vb + IV_N2_B, 0, 12, 8), c, A, st);
            exec_op(mk(OP_MM, MF_IN0_BFP8 | MF_SINGLE | MF_HAS_BIAS, FUTURE_MT, V_DT, D_TP,
                       B_XNV, B_QV, 0, 0, 0, 0, 0, 0, l, LOFF_CA_Q, vb + IV_CA_Q_B), c, A, st);
            exec_op(mk(OP_NORM, NF_RMS | NF_TP_RMS, FUTURE_MT, D_TP, D_TP,
                       B_QV, B_KTMP, 0, 0, 0, 0, 0, 0, 0, 0, vb + IV_CA_NQ, 0, 0, IMG_CAQ_NG, IMG_CAQ_TG), c, A, st);
            exec_op(mk(OP_ATTN, 0, FUTURE_MT, CTX_MT, D_TP, B_KTMP, B_KVC_ALL, B_VVC_ALL, B_CTXV,
                       vc_r0, vc_r0, 0, 0, 0, 0, 0, 0, 0, 0), c, A, st);
            exec_op(mk(OP_MM, MF_IN0_BFP8 | MF_SINGLE | MF_HAS_BIAS | MF_RES_ADD | MF_TP_AR,
                       FUTURE_MT, D_TP, V_DT,
                       B_CTXV, B_XV, 0, 0, 0, 0, 0, 0, l, LOFF_CA_O, vb + IV_CA_O_B), c, A, st);
            exec_op(mk(OP_NORM, NF_AFFINE | NF_STEPMOD | NF_OUT_BFP8, FUTURE_MT, V_DT, V_DT,
                       B_XV, B_XNV, 0, 0, 0, 0, 0, 0, 0, 0, mb + 3 * V_DT, mb + 4 * V_DT, 0, 12, 8), c, A, st);
            exec_op(mk(OP_MM, MF_IN0_BFP8 | MF_HAS_BIAS | MF_GELU | MF_OUT_BFP8, FUTURE_MT, V_DT, F_TP,
                       B_XNV, B_HV, 0, 0, 0, 0, 0, 0, l, LOFF_FFN0, vb + IV_FF0_B), c, A, st);
            exec_op(mk(OP_MM, MF_LARGEK | MF_SINGLE | MF_HAS_BIAS | MF_RES_GATE | MF_STEPMOD_GATE | MF_TP_AR,
                       FUTURE_MT, F_TP, V_DT,
                       B_HV, B_XV, 0, 0, 0, 0, 0, 0, l, LOFF_FFN2, vb + IV_FF2_B, mb + 5 * V_DT), c, A, st);
        }

        if (!is_cache) {
            const uint32_t omb = sbase + 180 * V_DT;
            const uint32_t delta_bits = ctrl[1 + s];
            exec_op(mk(OP_NORM, NF_AFFINE | NF_STEPMOD, FUTURE_MT, V_DT, V_DT,
                       B_XV, B_KTMP, 0, 0, 0, 0, 0, 0, 0, 0, omb + 0 * V_DT, omb + 1 * V_DT, 0, 12, 8), c, A, st);
            exec_op(mk(OP_MM, MF_WBF16 | MF_HAS_BIAS | MF_EULER, FUTURE_MT, V_DT, V_PT,
                       B_KTMP, B_XT, 0, 0, 0, 0, 0, 0, 30, WPOUT_OFF, BPOUT_OFF, 0, 0, 0, 0, delta_bits), c, A, st);
        }
    }
    *s_ptr(S_NCDONE) = 0xFFFFFFFFu;
    asm volatile("fence" ::: "memory");
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);

    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    rdp(C_COREXY, 256, 0, cbase(CB_SYNC) + COREXY_OFF);
    if constexpr (LW_IS_IMAGINE == 0) {
        const uint32_t optab_l1 = cbase(CB_OPTAB);
        const auto acc_optab = dram(C_OPTAB, sizeof(VidOp));
        for (uint32_t i = 0; i < NOPS; ++i) noc_async_read_page(i, acc_optab, optab_l1 + i * sizeof(VidOp));
    } else {
        rdp(C_CTRL, 128, 0, cbase(CB_SYNC) + CTRL_OFF);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    cb_push_back(CB_CONST, CST_N);

    if constexpr (LW_IS_IMAGINE == 0) {
        *s_ptr(S_NCDONE) = 1;
        asm volatile("fence" ::: "memory");
    }

    const uint32_t A = cbase(CB_ARENA);
    NState st;
    if (c.is_sender()) lw_tp_fab::vid_ar_ncrisc_init(st.ar_nst, TP_SIZE, c.sender_k, 2u * NCOL);

    if constexpr (LW_IS_IMAGINE == 0) {
        const VidOp* ops = reinterpret_cast<const VidOp*>(cbase(CB_OPTAB));
        for (uint32_t oi = 0; oi < NOPS; ++oi) exec_op(ops[oi], c, A, st);
    } else {
        run_imagine_loop(c, A, st);
    }

    push_opd(OP_DONE, 0, 0, 0, 0, 0, 0, 0, A);
}
