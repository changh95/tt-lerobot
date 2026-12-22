// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (FASTWAM_VIDEO_PREFILL) NCRISC (NoC 0):
//   - Weight feeders (y == 8) reading 8-bank striped bfp8/bf16 arenas + vertical multicast to y = 0..M-1
//   - Input feeders (y == 9, x < M) reading activation pieces + horizontal multicast across row y = x
//   - Compute cores (y < M) receiving weights/inputs + reading bias/gate/residual/norm/RoPE/QKV!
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
    uint32_t x, y, lin, wfx, wfy, ifx, ify, hubx, huby, colx, rowy, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
};

FW_OS void load_core(Core& c) {
    c.x = rta(R_X); c.y = rta(R_Y); c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX); c.wfy = rta(R_WFY);
    c.ifx = rta(R_IFX); c.ify = rta(R_IFY);
    c.hubx = rta(R_HUBX); c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX); c.rowy = rta(R_ROWY);
    c.rowx0 = rta(R_ROWX0); c.rowx1 = rta(R_ROWX1);
    c.gx0 = rta(R_GX0); c.gy0 = rta(R_GY0); c.gx1 = rta(R_GX1); c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
}

struct NState {
    uint32_t wbase[5] = {0, 0, 0, 0, 0};
    uint32_t ibase[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t nr_arr = 0;
    uint32_t nr_rdy = 0;
};

FW_OS void push_opd(uint32_t kind, uint32_t flags, uint32_t kt, uint32_t np, uint32_t a0, uint32_t a1, uint32_t A) {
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
FW_HOT void feed_weights(const VidOp& op, const Core& c, uint32_t A, uint32_t oi, NState& st) {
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
    const uint32_t nr = op.m_t;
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

FW_HOT void feed_inputs(const VidOp& op, const Core& c, uint32_t A, uint32_t oi, NState& st) {
    // Active for y == IF_Y (9) and x < op.m_t! Feeds row r = c.x to all active columns in row r!
    const uint32_t r = c.x;
    const uint32_t n_pairs = op.n_t >> 1;
    // All columns 0..NCOL-1 participate if n_pairs >= NCOL (always true: n_pairs in {16, 48, 64, 96, 144, 224}!)
    const uint32_t ndst = NCOL;
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const uint32_t piece = (op.k_t < PIECE) ? op.k_t : PIECE;
    const uint32_t nq = op.k_t / piece;
    const uint32_t pb = piece * T16;
    const uint32_t s0 = A;
    const uint32_t dst_base = A + (largek ? MMB_IN0 : MMA_IN0);
    const uint32_t ry = c.nocy[r];
    const uint32_t src_arg = C_BUF0 + op.src_buf;

    for (uint32_t q = 0; q < nq; ++q) {
        const uint32_t s = s0 + (q & 1) * pb;
        for (uint32_t k = 0; k < piece; ++k) {
            rdp(src_arg, T16, (op.src_r0 + r) * op.k_t + q * piece + k, s + k * T16);
        }
        noc_async_read_barrier();
        const uint32_t slot = largek ? (q % IN0_SLOTS) : q;
        if (largek) {
            wait_credits(S_I_RDY0, ndst, st.ibase, q + 1);
        }
        mcast_flag(
            c.rowx0, ry, c.rowx1, ry, ndst,
            s, dst_base + slot * pb, pb,
            S_SRC_I, S_I_VAL, (oi << 16) + q + 1);
    }
    if (largek) {
        for (uint32_t col = 0; col < ndst; ++col) st.ibase[col] += nq;
    }
}

FW_HOT void mm_compute_ncrisc(const VidOp& op, const Core& c, uint32_t A, uint32_t oi) {
    const uint32_t n_pairs = op.n_t >> 1;
    const uint32_t np = col_np(n_pairs, c.x);
    if (np == 0) return;
    const uint32_t p0 = col_p0(n_pairs, c.x);
    const bool largek = (op.flags & MF_LARGEK) != 0;
    const bool wbf16 = (op.flags & MF_WBF16) != 0;
    const bool has_bias = (op.flags & MF_HAS_BIAS) != 0;
    const bool has_res = (op.flags & (MF_RES_ADD | MF_RES_GATE)) != 0;
    const bool has_gate = (op.flags & MF_RES_GATE) != 0;
    const uint32_t piece = (op.k_t < PIECE) ? op.k_t : PIECE;
    const uint32_t nq = op.k_t / piece;
    const uint32_t wcb = wbf16 ? CB_W16 : CB_W8;
    const uint32_t wt_bytes = wbf16 ? T16 : T8;
    const uint32_t pt = 2 * piece;
    const uint32_t wpages = np * nq;
    const uint32_t fl = oi << 16;

    if (!largek) {
        cb_point(CB_IN0, A + MMA_IN0, op.k_t, T16);
        cb_point(wcb, A + MMA_W, W_SLOTS * pt, wt_bytes);
        if (has_bias || has_gate) cb_point(CB_S16, A + MMA_S16, 4, T16);
        if (has_res) cb_point(CB_S32, A + MMA_S32, 2, T32);

        // Wait for all nq input pieces (single horizontal multicast per piece)
        uint32_t ip = 0, wc = 0, wp = 0;
        // Interleave side reads per pair p after receiving weights & inputs!
        // First wait for all input pieces (only <= 8 pieces!) while simultaneously crediting weights!
        while (ip < nq) {
            if (s_read(S_I_VAL) >= fl + ip + 1) {
                cb_push_back(CB_IN0, piece);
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
        }
        // Stream remaining weights + push bias/gate/residual per pair p!
        uint32_t p_side = 0;
        const uint32_t s16_n = (has_bias ? 2 : 0) + (has_gate ? 2 : 0);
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
                if (s16_n > 0 && cb_free(CB_S16) >= s16_n && (!has_res || cb_free(CB_S32) >= 2)) {
                    cb_reserve_back(CB_S16, s16_n);
                    uint32_t dst16 = get_write_ptr(CB_S16);
                    if (has_bias) {
                        rdp(C_VEC, T16, op.vec0_off + c0, dst16);
                        rdp(C_VEC, T16, op.vec0_off + c0 + 1, dst16 + T16);
                        dst16 += 2 * T16;
                    }
                    if (has_gate) {
                        rdp(C_VEC, T16, op.vec1_off + c0, dst16);
                        rdp(C_VEC, T16, op.vec1_off + c0 + 1, dst16 + T16);
                    }
                    if (has_res) {
                        cb_reserve_back(CB_S32, 2);
                        const uint32_t dst32 = get_write_ptr(CB_S32);
                        rdp(C_BUF0 + B_XV, T32, c.y * 96 + c0, dst32);
                        rdp(C_BUF0 + B_XV, T32, c.y * 96 + c0 + 1, dst32 + T32);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_S16, s16_n);
                    if (has_res) cb_push_back(CB_S32, 2);
                    ++p_side;
                } else if (s16_n == 0) {
                    if (has_res) {
                        if (cb_free(CB_S32) >= 2) {
                            cb_reserve_back(CB_S32, 2);
                            const uint32_t dst32 = get_write_ptr(CB_S32);
                            rdp(C_BUF0 + B_XV, T32, c.y * 96 + c0, dst32);
                            rdp(C_BUF0 + B_XV, T32, c.y * 96 + c0 + 1, dst32 + T32);
                            noc_async_read_barrier();
                            cb_push_back(CB_S32, 2);
                            ++p_side;
                        }
                    } else {
                        ++p_side;
                    }
                }
            }
        }
    } else {
        // Case B: K_t = 448 (q outer, p inner), np <= 5 pairs (<= 10 output tiles)
        cb_point(CB_IN0, A + MMB_IN0, IN0_SLOTS * piece, T16);
        cb_point(wcb, A + MMB_W, W_SLOTS * pt, wt_bytes);
        const uint32_t nt_out = 2 * np;
        cb_point(CB_S16, A + MMB_S16, 2 * nt_out, T16);  // bias[nt_out] + gate[nt_out]
        cb_point(CB_S32, A + MMB_S32, nt_out, T32);      // residual[nt_out]

        // Preload bias[nt_out], gate[nt_out], residual[nt_out] ONCE before the q-loop!
        cb_reserve_back(CB_S16, 2 * nt_out);
        cb_reserve_back(CB_S32, nt_out);
        const uint32_t b_l1 = get_write_ptr(CB_S16);
        const uint32_t g_l1 = b_l1 + nt_out * T16;
        const uint32_t r_l1 = get_write_ptr(CB_S32);
        const uint32_t c0 = 2 * p0;
        for (uint32_t j = 0; j < nt_out; ++j) {
            rdp(C_VEC, T16, op.vec0_off + c0 + j, b_l1 + j * T16);
            rdp(C_VEC, T16, op.vec1_off + c0 + j, g_l1 + j * T16);
            rdp(C_BUF0 + B_XV, T32, c.y * 96 + c0 + j, r_l1 + j * T32);
        }
        noc_async_read_barrier();
        cb_push_back(CB_S16, 2 * nt_out);
        cb_push_back(CB_S32, nt_out);

        uint32_t ic = 0, ip = 0, wc = 0, wp = 0;
        while (ip < nq || wp < wpages) {
            if (ic < nq && cb_free(CB_IN0) >= (ic - ip + 1) * piece) {
                inc_w(c.ifx, c.ify, S_I_RDY0 + c.x);
                ++ic;
            }
            if (ip < ic && s_read(S_I_VAL) >= fl + ip + 1) {
                cb_push_back(CB_IN0, piece);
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
        }
    }
}

// ------------------------------------------------------------------ OP_NORM
FW_HOT void run_norm_ncrisc(const VidOp& op, const Core& c, uint32_t A, NState& st) {
    const uint32_t ng = op.aux0;  // 24 (for M=4) or 16 (for M=5)
    const uint32_t tg = op.aux1;  // 4 (for M=4) or 6 (for M=5)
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
    const bool is_leader = (g == 0);
    const uint32_t c0 = g * tg;
    const uint32_t n_stat = is_rms ? 1 : 2;

    push_opd(OP_NORM, op.flags, op.k_t, tg, is_leader ? 1 : 0, ng, A);

    // 1) Read input tiles (tg tiles)
    const uint32_t src_arg = C_BUF0 + op.src_buf;
    if (in_fp32) {
        cb_point(CB_X32, A + NM_X32, tg, T32);
        cb_reserve_back(CB_X32, tg);
        const uint32_t dst = get_write_ptr(CB_X32);
        for (uint32_t i = 0; i < tg; ++i) rdp(src_arg, T32, (op.src_r0 + r) * 96 + c0 + i, dst + i * T32);
    } else {
        cb_point(CB_X16, A + NM_X16, tg, T16);
        cb_reserve_back(CB_X16, tg);
        const uint32_t dst = get_write_ptr(CB_X16);
        for (uint32_t i = 0; i < tg; ++i) rdp(src_arg, T16, (op.src_r0 + r) * 96 + c0 + i, dst + i * T16);
    }

    // 2) Read norm weights (+ shift/bias if NF_AFFINE; + cos[2]/sin[2] if NF_ROPE) into CB_S16
    const uint32_t s16_cnt = tg + (is_aff ? tg : 0) + (is_rope ? 4 : 0);
    cb_point(CB_S16, A + NM_S16, s16_cnt, T16);
    cb_reserve_back(CB_S16, s16_cnt);
    uint32_t sdst = get_write_ptr(CB_S16);
    for (uint32_t i = 0; i < tg; ++i) {
        rdp(C_VEC, T16, op.vec0_off + c0 + i, sdst + i * T16);
    }
    sdst += tg * T16;
    if (is_aff) {
        for (uint32_t i = 0; i < tg; ++i) {
            rdp(C_VEC, T16, op.vec1_off + c0 + i, sdst + i * T16);
        }
        sdst += tg * T16;
    }
    if (is_rope) {
        // C_ROPE layout: [cos: 4 rows x 2 tiles (0..7), sin: 4 rows x 2 tiles (8..15)]
        rdp(C_ROPE, T16, r * 2 + 0, sdst + 0 * T16);
        rdp(C_ROPE, T16, r * 2 + 1, sdst + 1 * T16);
        rdp(C_ROPE, T16, 8 + r * 2 + 0, sdst + 2 * T16);
        rdp(C_ROPE, T16, 8 + r * 2 + 1, sdst + 3 * T16);
    }
    noc_async_read_barrier();
    if (in_fp32) cb_push_back(CB_X32, tg); else cb_push_back(CB_X16, tg);
    cb_push_back(CB_S16, s16_cnt);

    // 3) Sync with BRISC-driven stats gather/broadcast:
    if (is_leader) {
        // Leader waits for all ng-1 peers to write into A + NM_STAT + g * n_stat * T32 (plus leader's own g=0!)
        // Wait: leader's own g=0 is written by leader BRISC -> signal S_NR_ARR gets ng increments (including self)!
        cb_point(CB_STAT, A + NM_STAT, ng * n_stat, T32);
        cb_reserve_back(CB_STAT, ng * n_stat);
        st.nr_arr += ng;
        wait_ge(S_NR_ARR, st.nr_arr);
        cb_push_back(CB_STAT, ng * n_stat);
    }
    // Every active core (including leader!) waits for [mu, rstd] / [rstd] written into A + NM_MR by leader BRISC!
    cb_point(CB_MR, A + NM_MR, n_stat, T32);
    cb_reserve_back(CB_MR, n_stat);
    st.nr_rdy += 1;
    wait_ge(S_NR_RDY, st.nr_rdy);
    cb_push_back(CB_MR, n_stat);
}

// ------------------------------------------------------------------ OP_ATTN
FW_HOT void run_attn_ncrisc(const VidOp& op, const Core& c, uint32_t A) {
    if (c.lin >= 96) {
        push_opd(0xFF, 0, 0, 0, 0, 0, A);
        return;
    }
    const uint32_t r = c.lin / 24;
    const uint32_t h = c.lin - r * 24;
    const uint32_t kv_mt = op.k_t;  // 4 (self) or 5 (cross)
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

    for (uint32_t d = 0; d < 4; ++d) {
        rdp(q_arg, T16, r * 96 + h * 4 + d, ql1 + d * T16);
    }
    for (uint32_t kt = 0; kt < kv_mt; ++kt) {
        for (uint32_t d = 0; d < 4; ++d) {
            rdp(k_arg, T16, (op.dst0_r0 + kt) * 96 + h * 4 + d, kl1 + (kt * 4 + d) * T16);
            rdp(v_arg, T16, (op.dst1_r0 + kt) * 96 + h * 4 + d, vl1 + (kt * 4 + d) * T16);
        }
    }
    rdp(C_MSK, T16, op.aux0, get_write_ptr(CB_MSK));
    noc_async_read_barrier();
    cb_push_back(CB_Q, 4);
    cb_push_back(CB_K, kv_mt * 4);
    cb_push_back(CB_V, kv_mt * 4);
    cb_push_back(CB_MSK, 1);
}

// ------------------------------------------------------------------ OP_INIT_X (bf16 -> fp32)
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
    for (uint32_t i = 0; i < 4; ++i) {
        rdp(C_BUF0 + op.src_buf, T16, r * 96 + g * 4 + i, dst + i * T16);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X16, 4);
}

// ------------------------------------------------------------------ OP_COPY_CTX (text[0..3] -> ctx[0..3])
FW_HOT void run_copy_ctx_ncrisc(const VidOp& op, const Core& c, uint32_t A) {
    // 4 * 128 = 512 tiles striped across all 110 cores (pure data copy, TRISC NOP!)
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

    // Load 4 constant tiles + core_xy table (256 B)
    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }
    rdp(C_COREXY, 256, 0, cbase(CB_SYNC) + COREXY_OFF);
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N);

    const uint32_t A = cbase(CB_ARENA);
    const auto acc_optab = dram(C_OPTAB, sizeof(VidOp));
    const uint32_t curop_l1 = cbase(CB_SYNC) + CUROP_OFF;
    NState st;

    for (uint32_t oi = 0; oi < NOPS; ++oi) {
        // Read current VidOp into CB_SYNC + CUROP_OFF (shared with BRISC!)
        noc_async_read_page(oi, acc_optab, curop_l1);
        noc_async_read_barrier();
        const VidOp op = *reinterpret_cast<const VidOp*>(curop_l1);

        // Notify BRISC that op `oi` is loaded in CUROP_OFF (S_NCDONE = 2*oi + 1)
        *s_ptr(S_NCDONE) = 2 * oi + 1;
        asm volatile("fence" ::: "memory");

        switch (op.kind) {
            case OP_COPY_CTX:
                run_copy_ctx_ncrisc(op, c, A);
                break;
            case OP_INIT_X:
                run_init_x_ncrisc(op, c, A);
                break;
            case OP_MM:
                if (c.y < op.m_t) {
                    const uint32_t np = col_np(op.n_t >> 1, c.x);
                    push_opd(OP_MM, op.flags, op.k_t, np, 0, 0, A);
                    mm_compute_ncrisc(op, c, A, oi);
                } else {
                    push_opd(0xFF, 0, 0, 0, 0, 0, A);
                    if (c.y == WF_Y) {
                        feed_weights(op, c, A, oi, st);
                    } else if (c.y == IF_Y && c.x < op.m_t) {
                        feed_inputs(op, c, A, oi, st);
                    }
                }
                break;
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

        // Notify BRISC NCRISC finished op `oi`, wait for global barrier
        *s_ptr(S_NCDONE) = 2 * oi + 2;
        asm volatile("fence" ::: "memory");
        wait_ge(S_BRDONE, oi + 1);
    }
    push_opd(OP_DONE, 0, 0, 0, 0, 0, A);
}
