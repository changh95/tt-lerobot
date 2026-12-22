// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL & LW_VIDEO_IMAGINE) NCRISC (NoC 0):
//   - Weight feeders (y == 8) reading 8-bank striped bfp8/bf16 arenas + vertical multicast to y = 0..nr-1
//   - Primary input feeders (y == 9, x < nr) + secondary input feeders (y == 7, x < m_t-7 when m_t == 13)
//   - Compute cores (y < nr) supporting r_cnt in {1, 2} for zero-duplicate weight reads on M_T = 13!
//   - Stage 2 (LW_IS_IMAGINE == 0): reads static VidOp[NOPS] table
//   - Stage 3 (LW_IS_IMAGINE == 1): executes runtime imagine_steps (0..8) Euler loop + final imagine_sigma cache pass!
#include "api/dataflow/dataflow_api.h"
#include "lv_vid_defs.hpp"

using namespace lw;
using namespace lvv;

namespace {

constexpr uint32_t NOPS = get_compile_time_arg_val(CT_NOPS);
constexpr uint32_t VBASE_IMG = get_compile_time_arg_val(CT_VBASE_IMG);
constexpr uint32_t BPATCH_OFF = get_compile_time_arg_val(CT_BPATCH_OFF);
constexpr uint32_t BPOUT_OFF = get_compile_time_arg_val(CT_BPOUT_OFF);
constexpr uint32_t WPATCH_OFF = get_compile_time_arg_val(CT_WPATCH_OFF);
constexpr uint32_t WPOUT_OFF = get_compile_time_arg_val(CT_WPOUT_OFF);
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
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ndst,
    uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flg_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(x0, y0, x1, y1, dst), bytes, ndst, true);
        noc_async_writes_flushed();
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, if0x, if0y, if1x, if1y, hubx, huby, colx, rowy, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
};

LW_OS void load_core(Core& c) {
    c.x = rta(R_X); c.y = rta(R_Y); c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX); c.wfy = rta(R_WFY);
    c.if0x = rta(R_IF0X); c.if0y = rta(R_IF0Y);
    c.if1x = rta(R_IF1X); c.if1y = rta(R_IF1Y);
    c.hubx = rta(R_HUBX); c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX); c.rowy = rta(R_ROWY);
    c.rowx0 = rta(R_ROWX0); c.rowx1 = rta(R_ROWX1);
    c.gx0 = rta(R_GX0); c.gy0 = rta(R_GY0); c.gx1 = rta(R_GX1); c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
}

struct NState {
    uint32_t wbase[7] = {0, 0, 0, 0, 0, 0, 0};
    uint32_t i0base[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t i1base[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr_arr = 0;
    uint32_t nr_rdy = 0;
    uint32_t oi = 0;
};

LW_OS void push_opd(uint32_t kind, uint32_t flags, uint32_t kt, uint32_t np, uint32_t a0, uint32_t a1, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    d[OD_KIND] = kind;
    d[OD_FLAGS] = flags;
    d[OD_KT] = kt;
    d[OD_NP] = np;
    d[OD_ARG0] = a0;
    d[OD_ARG1] = a1;
    d[OD_BASE] = A;
    cb_push_back(CB_OPD, 1);
}

// ------------------------------------------------------------------ OP_MM
LW_HOT void feed_weights(const VidOp& op, const Core& c, uint32_t A, uint32_t oi, NState& st) {
    const uint32_t n_pairs = op.n_t >> 1;
    const uint32_t np = col_np(n_pairs, c.x);
    if (np == 0) return;
    const uint32_t p0 = col_p0(n_pairs, c.x);
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const bool wbf16 = (op.flags & MF_WBF16) != 0;
    const uint32_t piece = (op.k_t < PIECE) ? op.k_t : PIECE;
    const uint32_t nq = op.k_t / piece;
    const uint32_t pages = np * nq;
    const uint32_t pb = 2 * piece * (wbf16 ? T16 : T8);
    const uint32_t warena = cra(C_WA0 + op.w_arena_id);
    const uint32_t nr = (op.m_t > 7) ? 7 : op.m_t;
    const uint32_t s0 = A;
    const uint32_t dst = A + (largek ? MMB_W : MMA_W);
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[nr - 1];

    auto issue = [&](uint32_t j) {
        const uint32_t g = largek ? ((j / np) * n_pairs + (p0 + (j % np))) : (p0 * nq + j);
        noc_async_read_set_trid(1 + (j & 1));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(g % N_BANKS, warena + op.w_off + (g / N_BANKS) * pb),
            s0 + (j & 1) * pb, pb);
    };
    issue(0);
    if (pages > 1) issue(1);
    for (uint32_t j = 0; j < pages; ++j) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (j & 1))) {
        }
        invalidate_l1_cache();
        wait_credits(S_W_RDY0, nr, st.wbase, j + 1);
        mcast_flag(
            c.colx, y0, c.colx, y1, nr,
            s0 + (j & 1) * pb, dst + (j % W_SLOTS) * pb, pb,
            S_SRC_W, S_W_VAL, (oi << 16) + j + 1);
        if (j + 2 < pages) issue(j + 2);
    }
    noc_async_read_set_trid(0);
    for (uint32_t r = 0; r < nr; ++r) st.wbase[r] += pages;
}

LW_HOT void feed_inputs_row(
    const VidOp& op, const Core& c, uint32_t A, uint32_t oi, bool is_r1,
    uint32_t* ibase) {
    // Primary (is_r1=false): y==9, x < nr -> feeds row r = c.x into logical compute row y = c.x
    // Secondary (is_r1=true): y==7, x < m_t-7 -> feeds row r = c.x + 7 into logical compute row y = c.x
    const uint32_t comp_y = c.x;
    const uint32_t r = is_r1 ? (comp_y + 7) : comp_y;
    const uint32_t ndst = NCOL;
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const uint32_t piece = (op.k_t < PIECE) ? op.k_t : PIECE;
    const uint32_t nq = op.k_t / piece;
    const uint32_t pb = piece * T16;
    const uint32_t s0 = A;
    const uint32_t ry = c.nocy[comp_y];
    const uint32_t src_arg = C_BUF0 + op.src_buf;
    const uint32_t rdy_w0 = is_r1 ? S_I1_RDY0 : S_I0_RDY0;
    const uint32_t src_w = is_r1 ? S_SRC_I1 : S_SRC_I0;
    const uint32_t flg_w = is_r1 ? S_I1_VAL : S_I0_VAL;

    const bool comp_has_r1 = (comp_y + 7 < op.m_t);
    const uint32_t slot_stride = (comp_has_r1 ? 2 : 1) * pb;
    const uint32_t dst_base = A + (largek ? MMB_IN0 : MMA_IN0) + (is_r1 ? (largek ? pb : op.k_t * T16) : 0);

    for (uint32_t q = 0; q < nq; ++q) {
        const uint32_t s = s0 + (q & 1) * pb;
        for (uint32_t k = 0; k < piece; ++k) {
            rdp(src_arg, T16, (op.src_r0 + r) * op.k_t + q * piece + k, s + k * T16);
        }
        noc_async_read_barrier();
        const uint32_t dst_addr = largek ? (dst_base + (q % IN0_SLOTS) * slot_stride) : (dst_base + q * pb);
        if (largek) {
            wait_credits(rdy_w0, ndst, ibase, q + 1);
        }
        mcast_flag(
            c.rowx0, ry, c.rowx1, ry, ndst,
            s, dst_addr, pb,
            src_w, flg_w, (oi << 16) + q + 1);
    }
    if (largek) {
        for (uint32_t col = 0; col < ndst; ++col) ibase[col] += nq;
    }
}

LW_HOT void mm_compute_ncrisc(const VidOp& op, const Core& c, uint32_t A, uint32_t oi) {
    const uint32_t n_pairs = op.n_t >> 1;
    const uint32_t np = col_np(n_pairs, c.x);
    if (np == 0) return;
    const uint32_t p0 = col_p0(n_pairs, c.x);
    const uint32_t r_cnt = (c.y + 7 < op.m_t) ? 2 : 1;
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const bool wbf16 = (op.flags & MF_WBF16) != 0;
    const bool has_bias = (op.flags & MF_HAS_BIAS) != 0;
    const bool has_euler = (op.flags & MF_EULER) != 0;
    const bool has_res = (op.flags & (MF_RES_ADD | MF_RES_GATE | MF_EULER)) != 0;
    const bool has_gate = (op.flags & MF_RES_GATE) != 0;
    const uint32_t gate_arg = (op.flags & MF_STEPMOD_GATE) ? C_STEPMOD : C_VEC;
    const uint32_t res_arg = C_BUF0 + (has_euler ? op.dst0_buf : B_XV);
    const uint32_t res_nt = has_euler ? op.n_t : V_DT;
    const uint32_t piece = (op.k_t < PIECE) ? op.k_t : PIECE;
    const uint32_t nq = op.k_t / piece;
    const uint32_t wcb = wbf16 ? CB_W16 : CB_W8;
    const uint32_t wt_bytes = wbf16 ? T16 : T8;
    const uint32_t pt = 2 * piece;
    const uint32_t wpages = np * nq;
    const uint32_t fl = oi << 16;

    if (!largek) {
        cb_point(CB_IN0, A + MMA_IN0, r_cnt * op.k_t, T16);
        cb_point(wcb, A + MMA_W, W_SLOTS * pt, wt_bytes);
        const uint32_t s16_n = (has_bias ? 2 : 0) + (has_gate ? 2 : 0);
        if (s16_n > 0) cb_point(CB_S16, A + MMA_S16, 4, T16);
        if (has_res) cb_point(CB_S32, A + MMA_S32, r_cnt * 2, T32);

        // Wait for ALL nq pieces of r0 (and r1 if r_cnt == 2) while simultaneously crediting weights!
        uint32_t wc = 0, wp = 0;
        bool in_pushed = false;
        while (!in_pushed) {
            const bool r0_ok = (s_read(S_I0_VAL) >= fl + nq);
            const bool r1_ok = (r_cnt == 1) || (s_read(S_I1_VAL) >= fl + nq);
            if (r0_ok && r1_ok) {
                cb_push_back(CB_IN0, r_cnt * op.k_t);
                in_pushed = true;
            }
            if (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
                inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
                ++wc;
            }
            if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
                cb_push_back(wcb, pt);
                ++wp;
            }
        }

        uint32_t p_side = 0;
        while (wp < wpages || p_side < np) {
            if (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
                inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
                ++wc;
            }
            if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
                cb_push_back(wcb, pt);
                ++wp;
            }
            if (p_side < np && wp >= p_side * nq + 1) {
                const uint32_t c0 = 2 * (p0 + p_side);
                if (s16_n > 0 && cb_free(CB_S16) >= s16_n && (!has_res || cb_free(CB_S32) >= r_cnt * 2)) {
                    cb_reserve_back(CB_S16, s16_n);
                    uint32_t dst16 = get_write_ptr(CB_S16);
                    if (has_bias) {
                        rdp(C_VEC, T16, op.vec0_off + c0, dst16);
                        rdp(C_VEC, T16, op.vec0_off + c0 + 1, dst16 + T16);
                        dst16 += 2 * T16;
                    }
                    if (has_gate) {
                        rdp(gate_arg, T16, op.vec1_off + c0, dst16);
                        rdp(gate_arg, T16, op.vec1_off + c0 + 1, dst16 + T16);
                    }
                    if (has_res) {
                        cb_reserve_back(CB_S32, r_cnt * 2);
                        const uint32_t dst32 = get_write_ptr(CB_S32);
                        rdp(res_arg, T32, c.y * res_nt + c0, dst32);
                        rdp(res_arg, T32, c.y * res_nt + c0 + 1, dst32 + T32);
                        if (r_cnt == 2) {
                            rdp(res_arg, T32, (c.y + 7) * res_nt + c0, dst32 + 2 * T32);
                            rdp(res_arg, T32, (c.y + 7) * res_nt + c0 + 1, dst32 + 3 * T32);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_S16, s16_n);
                    if (has_res) cb_push_back(CB_S32, r_cnt * 2);
                    ++p_side;
                } else if (s16_n == 0) {
                    if (has_res) {
                        if (cb_free(CB_S32) >= r_cnt * 2) {
                            cb_reserve_back(CB_S32, r_cnt * 2);
                            const uint32_t dst32 = get_write_ptr(CB_S32);
                            rdp(res_arg, T32, c.y * res_nt + c0, dst32);
                            rdp(res_arg, T32, c.y * res_nt + c0 + 1, dst32 + T32);
                            if (r_cnt == 2) {
                                rdp(res_arg, T32, (c.y + 7) * res_nt + c0, dst32 + 2 * T32);
                                rdp(res_arg, T32, (c.y + 7) * res_nt + c0 + 1, dst32 + 3 * T32);
                            }
                            noc_async_read_barrier();
                            cb_push_back(CB_S32, r_cnt * 2);
                            ++p_side;
                        }
                    } else {
                        ++p_side;
                    }
                }
            }
        }
    } else {
        // Case B: K_t = 448, r_cnt in {1, 2}, np <= 5 pairs
        const uint32_t in_blk = r_cnt * piece;
        cb_point(CB_IN0, A + MMB_IN0, IN0_SLOTS * in_blk, T16);
        cb_point(wcb, A + MMB_W, W_SLOTS * pt, wt_bytes);
        const uint32_t nt_out = 2 * np;
        const uint32_t tot_out = r_cnt * nt_out;
        cb_point(CB_S16, A + MMB_S16, 2 * nt_out, T16);
        cb_point(CB_S32, A + MMB_S32, tot_out, T32);

        cb_reserve_back(CB_S16, 2 * nt_out);
        cb_reserve_back(CB_S32, tot_out);
        const uint32_t b_l1 = get_write_ptr(CB_S16);
        const uint32_t g_l1 = b_l1 + nt_out * T16;
        const uint32_t r_l1 = get_write_ptr(CB_S32);
        const uint32_t c0 = 2 * p0;
        for (uint32_t j = 0; j < nt_out; ++j) {
            rdp(C_VEC, T16, op.vec0_off + c0 + j, b_l1 + j * T16);
            rdp(gate_arg, T16, op.vec1_off + c0 + j, g_l1 + j * T16);
            rdp(C_BUF0 + B_XV, T32, c.y * V_DT + c0 + j, r_l1 + j * T32);
            if (r_cnt == 2) {
                rdp(C_BUF0 + B_XV, T32, (c.y + 7) * V_DT + c0 + j, r_l1 + (nt_out + j) * T32);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_S16, 2 * nt_out);
        cb_push_back(CB_S32, tot_out);

        uint32_t ic = 0, ip = 0, wc = 0, wp = 0;
        while (ip < nq || wp < wpages) {
            if (ic < nq && cb_free(CB_IN0) >= (ic - ip + 1) * in_blk) {
                inc_w(c.if0x, c.if0y, S_I0_RDY0 + c.x);
                if (r_cnt == 2) {
                    inc_w(c.if1x, c.if1y, S_I1_RDY0 + c.x);
                }
                ++ic;
            }
            if (ip < ic) {
                const bool r0_ok = (s_read(S_I0_VAL) >= fl + ip + 1);
                const bool r1_ok = (r_cnt == 1) || (s_read(S_I1_VAL) >= fl + ip + 1);
                if (r0_ok && r1_ok) {
                    cb_push_back(CB_IN0, in_blk);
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
        }
    }
}

// ------------------------------------------------------------------ OP_NORM
LW_HOT void run_norm_ncrisc(const VidOp& op, const Core& c, uint32_t A, NState& st) {
    const uint32_t ng = op.aux0;  // 8 (M=13), 12 (M=7), or 16 (M=5)
    const uint32_t tg = op.aux1;  // 12 (M=13), 8 (M=7), or 6 (M=5)
    const uint32_t active = op.m_t * ng;
    if (c.lin >= active) {
        push_opd(0xFF, 0, 0, 0, 0, 0, A);
        return;
    }
    const uint32_t r = c.lin / ng;
    const uint32_t g = c.lin - r * ng;
    const bool is_rms = (op.flags & NF_RMS) != 0;
    const bool is_rope = (op.flags & NF_ROPE) != 0;
    const bool in_fp32 = (op.flags & NF_IN_FP32) != 0;
    const bool is_aff = (op.flags & NF_AFFINE) != 0;
    const uint32_t vec_arg = (op.flags & NF_STEPMOD) ? C_STEPMOD : C_VEC;
    const bool is_leader = (g == 0);
    const uint32_t c0 = g * tg;
    const uint32_t n_stat = is_rms ? 1 : 2;

    push_opd(OP_NORM, op.flags, op.k_t, tg, is_leader ? 1 : 0, ng, A);

    const uint32_t src_arg = C_BUF0 + op.src_buf;
    if (in_fp32) {
        cb_point(CB_X32, A + NM_X32, tg, T32);
        cb_reserve_back(CB_X32, tg);
        const uint32_t dst = get_write_ptr(CB_X32);
        for (uint32_t i = 0; i < tg; ++i) rdp(src_arg, T32, (op.src_r0 + r) * V_DT + c0 + i, dst + i * T32);
    } else {
        cb_point(CB_X16, A + NM_X16, tg, T16);
        cb_reserve_back(CB_X16, tg);
        const uint32_t dst = get_write_ptr(CB_X16);
        for (uint32_t i = 0; i < tg; ++i) rdp(src_arg, T16, (op.src_r0 + r) * V_DT + c0 + i, dst + i * T16);
    }

    const uint32_t s16_cnt = tg + (is_aff ? tg : 0) + (is_rope ? 4 : 0);
    cb_point(CB_S16, A + NM_S16, s16_cnt, T16);
    cb_reserve_back(CB_S16, s16_cnt);
    uint32_t sdst = get_write_ptr(CB_S16);
    for (uint32_t i = 0; i < tg; ++i) rdp(vec_arg, T16, op.vec0_off + c0 + i, sdst + i * T16);
    sdst += tg * T16;
    if (is_aff) {
        for (uint32_t i = 0; i < tg; ++i) rdp(vec_arg, T16, op.vec1_off + c0 + i, sdst + i * T16);
        sdst += tg * T16;
    }
    if (is_rope) {
        const bool is_fut = (op.flags & NF_ROPE_FUT) != 0;
        const uint32_t rarg = is_fut ? C_ROPE_FUT : C_ROPE_CLEAN;
        const uint32_t sin_off = is_fut ? (FUTURE_MT * 2) : (CLEAN_MT * 2);
        rdp(rarg, T16, r * 2 + 0, sdst + 0 * T16);
        rdp(rarg, T16, r * 2 + 1, sdst + 1 * T16);
        rdp(rarg, T16, sin_off + r * 2 + 0, sdst + 2 * T16);
        rdp(rarg, T16, sin_off + r * 2 + 1, sdst + 3 * T16);
    }
    noc_async_read_barrier();
    if (in_fp32) cb_push_back(CB_X32, tg); else cb_push_back(CB_X16, tg);
    cb_push_back(CB_S16, s16_cnt);

    if (is_leader) {
        cb_point(CB_STAT, A + NM_STAT, ng * n_stat, T32);
        cb_reserve_back(CB_STAT, ng * n_stat);
        st.nr_arr += ng;
        wait_ge(S_NR_ARR, st.nr_arr);
        cb_push_back(CB_STAT, ng * n_stat);
    }
    cb_point(CB_MR, A + NM_MR, n_stat, T32);
    cb_reserve_back(CB_MR, n_stat);
    st.nr_rdy += 1;
    wait_ge(S_NR_RDY, st.nr_rdy);
    cb_push_back(CB_MR, n_stat);
}

// ------------------------------------------------------------------ OP_ATTN (striped across all 110 cores!)
LW_HOT void run_attn_ncrisc(const VidOp& op, const Core& c, uint32_t A) {
    const uint32_t total_items = op.m_t * 24;
    uint32_t n_items = 0;
    for (uint32_t it = c.lin; it < total_items; it += NCORES) ++n_items;
    const uint32_t kv_mt = op.k_t;  // 5, 13, or 20
    push_opd(OP_ATTN, op.flags, kv_mt, n_items, kv_mt, 0, A);
    if (n_items == 0) return;

    cb_point(CB_Q, A + AT_Q, 4, T16);
    cb_point(CB_K, A + AT_K, kv_mt * 4, T16);
    cb_point(CB_V, A + AT_V, kv_mt * 4, T16);
    cb_point(CB_MSK, A + AT_MSK, kv_mt, T16);

    const uint32_t q_arg = C_BUF0 + op.src_buf;
    const uint32_t k_arg = C_BUF0 + op.dst0_buf;
    const uint32_t v_arg = C_BUF0 + op.dst1_buf;
    const uint32_t msk_arg = (op.aux0 == 0) ? C_MSK_CROSS : ((op.aux0 == 1) ? C_MSK_CLEAN : C_MSK_FUT);

    for (uint32_t it = c.lin; it < total_items; it += NCORES) {
        const uint32_t r = it / 24;
        const uint32_t h = it - r * 24;
        cb_reserve_back(CB_Q, 4);
        cb_reserve_back(CB_K, kv_mt * 4);
        cb_reserve_back(CB_V, kv_mt * 4);
        cb_reserve_back(CB_MSK, kv_mt);

        const uint32_t ql1 = get_write_ptr(CB_Q);
        const uint32_t kl1 = get_write_ptr(CB_K);
        const uint32_t vl1 = get_write_ptr(CB_V);
        const uint32_t ml1 = get_write_ptr(CB_MSK);

        for (uint32_t d = 0; d < 4; ++d) {
            rdp(q_arg, T16, r * V_DT + h * 4 + d, ql1 + d * T16);
        }
        for (uint32_t kt = 0; kt < kv_mt; ++kt) {
            for (uint32_t d = 0; d < 4; ++d) {
                rdp(k_arg, T16, (op.dst0_r0 + kt) * V_DT + h * 4 + d, kl1 + (kt * 4 + d) * T16);
                rdp(v_arg, T16, (op.dst1_r0 + kt) * V_DT + h * 4 + d, vl1 + (kt * 4 + d) * T16);
            }
            const uint32_t mpg = (op.aux0 == 0) ? kt : (r * kv_mt + kt);
            rdp(msk_arg, T16, mpg, ml1 + kt * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, 4);
        cb_push_back(CB_K, kv_mt * 4);
        cb_push_back(CB_V, kv_mt * 4);
        cb_push_back(CB_MSK, kv_mt);
    }
}

// ------------------------------------------------------------------ Cast / Copy helpers
LW_HOT void run_cast_ncrisc(const VidOp& op, const Core& c, uint32_t A, bool to_fp32) {
    const uint32_t total = op.m_t * op.n_t;
    uint32_t n = 0;
    for (uint32_t t = c.lin; t < total; t += NCORES) ++n;
    push_opd(to_fp32 ? OP_CAST_16_32 : OP_CAST_32_16, 0, 0, n, 0, 0, A);
    if (n == 0) return;
    if (to_fp32) {
        cb_point(CB_X16, A + NM_X16, n, T16);
        cb_reserve_back(CB_X16, n);
        const uint32_t dst = get_write_ptr(CB_X16);
        uint32_t idx = 0;
        for (uint32_t t = c.lin; t < total; t += NCORES, ++idx) {
            rdp(C_BUF0 + op.src_buf, T16, t, dst + idx * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_X16, n);
    } else {
        cb_point(CB_X32, A + NM_X32, n, T32);
        cb_reserve_back(CB_X32, n);
        const uint32_t dst = get_write_ptr(CB_X32);
        uint32_t idx = 0;
        for (uint32_t t = c.lin; t < total; t += NCORES, ++idx) {
            rdp(C_BUF0 + op.src_buf, T32, t, dst + idx * T32);
        }
        noc_async_read_barrier();
        cb_push_back(CB_X32, n);
    }
}

LW_HOT void run_copy_ncrisc(const VidOp& op, const Core& c, uint32_t A, uint32_t tbytes) {
    push_opd(0xFF, 0, 0, 0, 0, 0, A);
    const uint32_t total = op.m_t * op.n_t;
    const auto acc_src = dram(C_BUF0 + op.src_buf, tbytes);
    const auto acc_dst = dram(C_BUF0 + op.dst0_buf, tbytes);
    for (uint32_t t = c.lin; t < total; t += NCORES) {
        noc_async_read_page(t, acc_src, A);
        noc_async_read_barrier();
        noc_async_write_page(t, acc_dst, A);
        noc_async_write_barrier();
    }
}

LW_HOT void exec_op(const VidOp& op, const Core& c, uint32_t A, NState& st) {
    const uint32_t oi = st.oi;
    const uint32_t curop_l1 = cbase(CB_SYNC) + CUROP_OFF;
    *reinterpret_cast<VidOp*>(curop_l1) = op;
    *s_ptr(S_NCDONE) = 2 * oi + 1;
    asm volatile("fence" ::: "memory");

    switch (op.kind) {
        case OP_COPY_CTX:
            run_copy_ncrisc(op, c, A, T16);
            break;
        case OP_COPY_32:
            run_copy_ncrisc(op, c, A, T32);
            break;
        case OP_CAST_16_32:
            run_cast_ncrisc(op, c, A, true);
            break;
        case OP_CAST_32_16:
            run_cast_ncrisc(op, c, A, false);
            break;
        case OP_MM: {
            const uint32_t nr = (op.m_t > 7) ? 7 : op.m_t;
            if (c.y < nr) {
                const uint32_t np = col_np(op.n_t >> 1, c.x);
                const uint32_t r_cnt = (c.y + 7 < op.m_t) ? 2 : 1;
                push_opd(OP_MM, op.flags, op.k_t, np, r_cnt, op.aux2, A);
                mm_compute_ncrisc(op, c, A, oi);
            } else {
                push_opd(0xFF, 0, 0, 0, 0, 0, A);
                if (c.y == WF_Y) {
                    feed_weights(op, c, A, oi, st);
                } else if (c.y == IF0_Y && c.x < nr) {
                    feed_inputs_row(op, c, A, oi, false, st.i0base);
                } else if (c.y == IF1_Y && op.m_t > 7 && c.x < op.m_t - 7) {
                    feed_inputs_row(op, c, A, oi, true, st.i1base);
                }
            }
            break;
        }
        case OP_NORM:
            run_norm_ncrisc(op, c, A, st);
            break;
        case OP_ATTN:
            run_attn_ncrisc(op, c, A);
            break;
        default:
            push_opd(0xFF, 0, 0, 0, 0, 0, A);
            break;
    }

    *s_ptr(S_NCDONE) = 2 * oi + 2;
    asm volatile("fence" ::: "memory");
    wait_ge(S_BRDONE, oi + 1);
    ++st.oi;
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
    if constexpr (LW_IS_IMAGINE != 0) {
        rdp(C_CTRL, 128, 0, cbase(CB_SYNC) + CTRL_OFF);
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N);

    const uint32_t A = cbase(CB_ARENA);
    NState st;

    if constexpr (LW_IS_IMAGINE == 0) {
        // Stage 2: LW_CLEAN_PREFILL static op table
        const auto acc_optab = dram(C_OPTAB, sizeof(VidOp));
        const uint32_t curop_l1 = cbase(CB_SYNC) + CUROP_OFF;
        for (uint32_t oi = 0; oi < NOPS; ++oi) {
            noc_async_read_page(oi, acc_optab, curop_l1);
            noc_async_read_barrier();
            const VidOp op = *reinterpret_cast<const VidOp*>(curop_l1);
            exec_op(op, c, A, st);
        }
    } else {
        // Stage 3: LW_VIDEO_IMAGINE runtime imagine_steps loop + final cache pass!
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

        // Copy initial future noise [7, 6] fp32 -> B_XT
        exec_op(mk(OP_COPY_32, 0, FUTURE_MT, 0, V_PT, B_FNOISE, B_XT), c, A, st);

        for (uint32_t s = 0; s <= imagine_steps; ++s) {
            const bool is_cache = (s == imagine_steps);
            const uint32_t sbase = s * MOD_STEP_STRIDE * V_DT;

            // Cast B_XT (fp32) -> B_XT16 (bf16) & patch_embedding -> B_XV (fp32)
            exec_op(mk(OP_CAST_32_16, 0, FUTURE_MT, 0, V_PT, B_XT, B_XT16), c, A, st);
            exec_op(mk(OP_MM, MF_WBF16 | MF_HAS_BIAS | MF_OUT_FP32, FUTURE_MT, V_PT, V_DT,
                       B_XT16, B_XV, 0, 0, 0, 0, 0, 0, 30, WPATCH_OFF, BPATCH_OFF), c, A, st);

            for (uint32_t l = 0; l < V_LAYERS; ++l) {
                const uint32_t vb = VBASE_IMG + l * IV_STRIDE;
                const uint32_t mb = sbase + l * 6 * V_DT;
                const uint32_t kv_r0 = l * TOTAL_KV_MT;
                const uint32_t fut_r0 = kv_r0 + CLEAN_MT;
                const uint32_t vc_r0 = l * CTX_MT;

                // 1. norm1 + mod_msa(s, l)
                exec_op(mk(OP_NORM, NF_IN_FP32 | NF_AFFINE | NF_STEPMOD, FUTURE_MT, V_DT, V_DT,
                           B_XV, B_XNV, 0, 0, 0, 0, 0, 0, 0, 0, mb + 0 * V_DT, mb + 1 * V_DT, 0, 12, 8), c, A, st);
                // 2. self_attn Q|K|V -> B_QV, B_KTMP, B_VV_ALL[fut_r0]
                exec_op(mk(OP_MM, MF_HAS_BIAS, FUTURE_MT, V_DT, 3 * V_DT, B_XNV,
                           B_QV, B_KTMP, B_VV_ALL, 0, 0, fut_r0, V_DT,
                           l, LOFF_SA_QKV, vb + IV_SA_QKV_B), c, A, st);
                // 3. norm_k + 3D RoPE(fut) -> B_KV_ALL[fut_r0]
                exec_op(mk(OP_NORM, NF_RMS | NF_ROPE | NF_ROPE_FUT, FUTURE_MT, V_DT, V_DT,
                           B_KTMP, B_KV_ALL, 0, 0, fut_r0, 0, 0, 0, 0, 0, vb + IV_SA_NK, 0, 0, 12, 8), c, A, st);

                if (is_cache && l == V_LAYERS - 1) {
                    break;
                }

                // 4. norm_q + 3D RoPE(fut) -> B_XNV
                exec_op(mk(OP_NORM, NF_RMS | NF_ROPE | NF_ROPE_FUT, FUTURE_MT, V_DT, V_DT,
                           B_QV, B_XNV, 0, 0, 0, 0, 0, 0, 0, 0, vb + IV_SA_NQ, 0, 0, 12, 8), c, A, st);
                // 5. Causal Self-Attn against K_v_all[kv_r0..kv_r0+19] (20 tiles: 13 clean + 7 future!)
                exec_op(mk(OP_ATTN, 0, FUTURE_MT, TOTAL_KV_MT, V_DT, B_XNV, B_KV_ALL, B_VV_ALL, B_CTXV,
                           kv_r0, kv_r0, 0, 0, 0, 0, 0, 0, 0, 2 /*MSK_FUT*/), c, A, st);
                // 6. sa_o + gated residual
                exec_op(mk(OP_MM, MF_HAS_BIAS | MF_RES_GATE | MF_STEPMOD_GATE, FUTURE_MT, V_DT, V_DT,
                           B_CTXV, B_XV, 0, 0, 0, 0, 0, 0, l, LOFF_SA_O, vb + IV_SA_O_B, mb + 2 * V_DT), c, A, st);
                // 7. norm2 (affine)
                exec_op(mk(OP_NORM, NF_IN_FP32 | NF_AFFINE, FUTURE_MT, V_DT, V_DT,
                           B_XV, B_XNV, 0, 0, 0, 0, 0, 0, 0, 0, vb + IV_N2_W, vb + IV_N2_B, 0, 12, 8), c, A, st);
                // 8. cross_attn Q + norm_q
                exec_op(mk(OP_MM, MF_HAS_BIAS, FUTURE_MT, V_DT, V_DT,
                           B_XNV, B_QV, 0, 0, 0, 0, 0, 0, l, LOFF_CA_Q, vb + IV_CA_Q_B), c, A, st);
                exec_op(mk(OP_NORM, NF_RMS, FUTURE_MT, V_DT, V_DT,
                           B_QV, B_XNV, 0, 0, 0, 0, 0, 0, 0, 0, vb + IV_CA_NQ, 0, 0, 12, 8), c, A, st);
                // 9. cross_attn SDPA against precomputed K_vc_all/V_vc_all[vc_r0] (5 tiles)
                exec_op(mk(OP_ATTN, 0, FUTURE_MT, CTX_MT, V_DT, B_XNV, B_KVC_ALL, B_VVC_ALL, B_CTXV,
                           vc_r0, vc_r0, 0, 0, 0, 0, 0, 0, 0, 0 /*MSK_CROSS*/), c, A, st);
                // 10. ca_o + residual
                exec_op(mk(OP_MM, MF_HAS_BIAS | MF_RES_ADD, FUTURE_MT, V_DT, V_DT,
                           B_CTXV, B_XV, 0, 0, 0, 0, 0, 0, l, LOFF_CA_O, vb + IV_CA_O_B), c, A, st);
                // 11. norm3 + mod_mlp(s, l)
                exec_op(mk(OP_NORM, NF_IN_FP32 | NF_AFFINE | NF_STEPMOD, FUTURE_MT, V_DT, V_DT,
                           B_XV, B_XNV, 0, 0, 0, 0, 0, 0, 0, 0, mb + 3 * V_DT, mb + 4 * V_DT, 0, 12, 8), c, A, st);
                // 12. ffn0 + GELU
                exec_op(mk(OP_MM, MF_HAS_BIAS | MF_GELU, FUTURE_MT, V_DT, V_FT,
                           B_XNV, B_HV, 0, 0, 0, 0, 0, 0, l, LOFF_FFN0, vb + IV_FF0_B), c, A, st);
                // 13. ffn2 (Case B!) + gated residual
                exec_op(mk(OP_MM, MF_LARGEK | MF_HAS_BIAS | MF_RES_GATE | MF_STEPMOD_GATE, FUTURE_MT, V_FT, V_DT,
                           B_HV, B_XV, 0, 0, 0, 0, 0, 0, l, LOFF_FFN2, vb + IV_FF2_B, mb + 5 * V_DT), c, A, st);
            }

            if (!is_cache) {
                const uint32_t omb = sbase + 180 * V_DT;
                const uint32_t delta_bits = ctrl[1 + s];
                // norm_out + mod_out(s) -> B_XNV
                exec_op(mk(OP_NORM, NF_IN_FP32 | NF_AFFINE | NF_STEPMOD, FUTURE_MT, V_DT, V_DT,
                           B_XV, B_XNV, 0, 0, 0, 0, 0, 0, 0, 0, omb + 0 * V_DT, omb + 1 * V_DT, 0, 12, 8), c, A, st);
                // proj_out + Euler step: B_XT += delta_s * (B_XNV @ W_proj_out + b_proj_out)
                exec_op(mk(OP_MM, MF_WBF16 | MF_HAS_BIAS | MF_EULER, FUTURE_MT, V_DT, V_PT,
                           B_XNV, B_XT, 0, 0, 0, 0, 0, 0, 30, WPOUT_OFF, BPOUT_OFF, 0, 0, 0, 0, delta_bits), c, A, st);
            }
        }
    }

    // Signal BRISC stream complete (S_NCDONE = 0xFFFFFFFF)
    *s_ptr(S_NCDONE) = 0xFFFFFFFFu;
    asm volatile("fence" ::: "memory");
    push_opd(OP_DONE, 0, 0, 0, 0, 0, A);
}
