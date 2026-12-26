// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (RDT2_PREFIX) v3 Roofline Turbo BRISC (NoC 1):
//   - Direct Token+Vision gather-tilize -> CB_EMB_IN -> Dual-NoC Fused RMS0 -> bf16 L1_IN0
//   - Row 9 (WF_Y = 9): pure NoC-1 vertical column weight multicast -> mbar!
//   - Dual-NoC East (NoC-1) for Fused RMSNorm (2-flag barrier), CTX_V load, AND 2-Half L1 H multicast!
//   - Dual-NoC 50/50 Causal Attention: slot==0 reads & 2D-mcasts V8 on NoC-1 || NCRISC KS on NoC-0!
//   - Pipelined noc_async_writes_flushed() on QKV/ATTN DRAM writebacks!
#include "api/dataflow/dataflow_api.h"
#include "rp_defs.hpp"

using namespace rdt2;
using namespace rp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t NB = get_compile_time_arg_val(CT_NB);
constexpr uint32_t OFF_O = get_compile_time_arg_val(CT_OFF_O);
constexpr uint32_t OFF_GU = get_compile_time_arg_val(CT_OFF_GU);
constexpr uint32_t OFF_DOWN0 = get_compile_time_arg_val(CT_OFF_DOWN0);
constexpr uint32_t OFF_DOWN1 = get_compile_time_arg_val(CT_OFF_DOWN1);
constexpr auto bacc_tile = TensorAccessorArgs<CT_ACC_TILE>();
constexpr auto bacc_rm = TensorAccessorArgs<bacc_tile.next_compile_time_args_offset()>();

FORCE_INLINE auto bdram_t(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_tile, cra(arg), page); }
FORCE_INLINE auto bdram_r(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_rm, cra(arg), page); }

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
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}
FORCE_INLINE void expand_row0(uint32_t src64, uint32_t dst_tile) {
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src64);
    volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    volatile tt_l1_ptr uint32_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + 512);
    for (uint32_t i = 0; i < 8; ++i) {
        f0[i] = s[i];
        f1[i] = s[8 + i];
    }
    asm volatile("fence" ::: "memory");
}

struct Core {
    uint32_t x, y, lin, hubx, huby, colx, rowx0, rowx1;
    uint32_t gx0, gy0, gx1, gy1;
    uint32_t kvx0, kvy0, kvx1, kvy1;
    uint32_t nocy[GRID_Y];
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

R2_OS void load_core(Core& c) {
    c.x = rta(R_X); c.y = rta(R_Y); c.lin = rta(R_LIN);
    c.hubx = rta(R_HUBX); c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX); c.rowx0 = rta(R_ROWX0); c.rowx1 = rta(R_ROWX1);
    c.gx0 = rta(R_GX0); c.gy0 = rta(R_GY0); c.gx1 = rta(R_GX1); c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
    c.kvx0 = rta(R_KV_X0); c.kvy0 = rta(R_KV_Y0);
    c.kvx1 = rta(R_KV_X1); c.kvy1 = rta(R_KV_Y1);
}

struct BState {
    uint32_t wbase[8] = {};
    uint32_t wf_base = 0;
    uint32_t mgen = 0;
    uint32_t rtok = 0;
    uint32_t htok = 0;
};

R2_OS void boot(const Core& c, uint32_t A) {
    for (uint32_t w = 0; w < S_WORDS; ++w) *s_ptr(w) = 0;
    volatile tt_l1_ptr uint32_t* bp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + L1_BIAS);
    for (uint32_t i = 0; i < (16 * T16) / 4; ++i) bp[i] = 0;
    asm volatile("fence" ::: "memory");
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(c.hubx, c.huby, sem_arr), 1);
    if (c.is_hub()) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(sem_go, mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, sem_go), NCORES - 1);
        noc_async_writes_flushed();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
}

R2_HOT void mbar(const Core& c, BState& st) {
    const uint32_t g = ++st.mgen;
    noc_async_write_barrier();
    inc_w(c.hubx, c.huby, S_MARR);
    if (c.is_hub()) {
        wait_ge(S_MARR, NCORES * g);
        *s_ptr(S_MGO) = g;
        mcast_flag(c.gx0, c.gy0, c.gx1, c.gy1, NCORES - 1, 0, 0, 0, S_SRC_MGO, S_MGO, g);
    }
    wait_ge(S_MGO, g);
}

R2_HOT void op_end(const Core& c, uint32_t& gop) {
    ++gop;
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    wait_ge(S_NCDONE, gop);
    inc_w(c.hubx, c.huby, S_ARR);
    if (c.is_hub()) {
        wait_ge(S_ARR, NCORES * gop);
        *s_ptr(S_GO) = gop;
        mcast_flag(c.gx0, c.gy0, c.gx1, c.gy1, NCORES - 1, 0, 0, 0, S_SRC_GO, S_GO, gop);
    }
    wait_ge(S_GO, gop);
}

R2_HOT void feed_w_mcast(uint32_t which, const Core& c, uint32_t A, uint32_t gop, BState& st) {
    const MmSpec sp = mm_spec(which, c.x, OFF_O, OFF_GU, OFF_DOWN0, OFF_DOWN1);
    const uint32_t pages = sp.np * sp.nq;
    if (pages > 0) {
        const uint32_t pb = sp.pb;
        const uint32_t dst = A + sp.dst_off;
        const uint32_t ya = c.nocy[0], yb = c.nocy[NB - 1];
        const uint32_t y_lo = (ya < yb) ? ya : yb;
        const uint32_t y_hi = (ya < yb) ? yb : ya;
        uint32_t slot = 0;
        for (uint32_t j = 0; j < pages; ++j) {
            wait_ge(S_WF_PROD, st.wf_base + j + 1);
            wait_credits(S_W_RDY0, NB, st.wbase, j + 1);
            const uint32_t s_src = S_SRC_W0 + (j & 7u);
            noc_async_write_multicast(
                A + (j & 7u) * FEED_SLOT_STRIDE,
                mcast_addr(c.colx, y_lo, c.colx, y_hi, dst + slot * pb), pb, NB, true);
            *s_ptr(s_src) = (gop << 16) + j + 1;
            noc_semaphore_set_multicast(
                s_addr(s_src), mcast_addr(c.colx, y_lo, c.colx, y_hi, s_addr(S_W_VAL)), NB);
            if ((j & 3u) == 3u || j + 1 == pages) {
                noc_async_writes_flushed();
                asm volatile("fence" ::: "memory");
                *s_ptr(S_WF_CONS) = st.wf_base + j + 1;
            }
            if (++slot == sp.w_slots) slot = 0;
        }
        st.wf_base += pages;
        for (uint32_t r = 0; r < NB; ++r) st.wbase[r] += pages;
    }
    mbar(c, st);
}

R2_OS void run_embed_brisc(const Core& c, uint32_t A) {
    if (c.y >= NB) return;
    const uint32_t q0 = split_we_0(L_DQ, c.x);
    const uint32_t nq_c = split_we_n(L_DQ, c.x);
    const uint32_t c0 = q0 * 4;
    const uint32_t n_own = nq_c * 4;
    const uint32_t col_bytes = n_own * 64;
    const uint32_t col_off = c0 * 64;

    const auto tacc = bdram_r(C_TOK, PT * 32 * 4);
    noc_async_read(tacc.get_noc_addr(0, 0), A + L1_TOK_L1, PT * 32 * 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* toks = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(A + L1_TOK_L1);

    const auto eacc = bdram_r(C_EMB, L_D * 64);
    const auto iacc = bdram_r(C_IMG_OUT, L_D * 64);
    const uint32_t rm_base = A + L1_EMB_RM;
    const uint32_t row0 = c.y * RPB * 32;
    const uint32_t max_tok = PT * 32;
    for (uint32_t i = 0; i < RPB * 32; ++i) {
        const uint32_t ridx = (row0 + i < max_tok) ? (row0 + i) : (max_tok - 1);
        const uint32_t tok = toks[ridx];
        const uint32_t dst = rm_base + i * col_bytes;
        if (tok & 0x80000000u) {
            noc_async_read(iacc.get_noc_addr(tok & 0x7FFFFFFFu, col_off), dst, col_bytes);
        } else {
            noc_async_read(eacc.get_noc_addr(tok, col_off), dst, col_bytes);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    cb_point(CB_EMB_IN, A + L1_RMS_O16, RPB * n_own, T16);
    cb_reserve_back(CB_EMB_IN, RPB * n_own);
    const uint32_t ob = get_write_ptr(CB_EMB_IN);
    for (uint32_t pi = 0; pi < nq_c; ++pi) {
        for (uint32_t r = 0; r < RPB; ++r) {
            for (uint32_t t = 0; t < 4; ++t) {
                const uint32_t tc = pi * 4 + t;
                const uint32_t dt = ob + (pi * 8 + r * 4 + t) * T16;
                for (uint32_t row = 0; row < 32; ++row) {
                    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(rm_base + (r * 32 + row) * col_bytes + tc * 64);
                    const uint32_t* s1 = s0 + 8;
                    const uint32_t f_off = (row >> 4) * 1024u + (row & 15u) * 32u;
                    uint32_t* d0 = reinterpret_cast<uint32_t*>(dt + f_off);
                    uint32_t* d1 = d0 + 128;
                    for (uint32_t w = 0; w < 8; ++w) { d0[w] = s0[w]; d1[w] = s1[w]; }
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(CB_EMB_IN, RPB * n_own);
}

// Dual-NoC 2-flag Fused RMSNorm BRISC handler (East x >= 5 on NoC-1 || West x < 5 delegated to NCRISC NoC-0!)
R2_HOT void fused_rms_brisc(const Core& c, uint32_t norm_idx, bool out_bfp8, uint32_t A, uint32_t gop, BState& st, bool do_mbar) {
    const uint32_t c0 = split_we_0(L_DQ, c.x) * 4;
    const uint32_t n_own = split_we_n(L_DQ, c.x) * 4;
    const uint32_t ry = c.nocy[c.y];
    const uint32_t fl = (gop << 16) + 1;

    cb_point(CB_STAT, A + L1_RMS_STAT, RPB, T32);
    cb_wait_front(CB_STAT, RPB);
    if (do_mbar) mbar(c, st);

    if (c.x < 5) {
        asm volatile("fence" ::: "memory");
        *s_ptr(S_RMS_S) = fl;
        wait_ge(S_RX0, fl);
    } else {
        const uint32_t stat_src = get_read_ptr(CB_STAT);
        const uint32_t stat_dst = A + L1_RMS_R + c.x * RPB * T32;
        if (c.x + 1 < NCOL) wait_ge(S_RTOK, ++st.rtok);
        noc_async_write_multicast_loopback_src(stat_src, mcast_addr(c.rowx0, ry, c.rowx1, ry, stat_dst), RPB * T32, NCOL, false);
        noc_async_write_barrier();
        if (c.x > 5) {
            inc_w(cra(C_NOCX0 + c.x - 1), ry, S_RTOK);
        } else {
            *s_ptr(S_SRC_RX) = fl;
            noc_semaphore_set_multicast(s_addr(S_SRC_RX), mcast_addr(c.rowx0, ry, c.rowx1, ry, s_addr(S_RX0 + 1)), NCOL - 1);
            noc_async_writes_flushed();
            *s_ptr(S_RX0 + 1) = fl;
            asm volatile("fence" ::: "memory");
        }
    }
    cb_pop_front(CB_STAT, RPB);

    cb_point(CB_BIAS, A + L1_BIAS, 16, T16);
    cb_reserve_back(CB_BIAS, n_own);
    const uint32_t wr = get_write_ptr(CB_BIAS);
    const uint32_t gb = cbase(CB_GAM) + norm_idx * 12 * 64;
    for (uint32_t ci = 0; ci < n_own; ++ci) expand_row0(gb + ci * 64, wr + ci * T16);
    cb_push_back(CB_BIAS, n_own);

    const uint32_t nout = RPB * n_own;
    const uint32_t ocb = out_bfp8 ? CB_O8 : CB_O16;
    const uint32_t tb = out_bfp8 ? T8 : T16;
    cb_point(ocb, A + L1_RMS_O16, nout, tb);
    cb_wait_front(ocb, nout);
    if (c.x < 5) {
        asm volatile("fence" ::: "memory");
        *s_ptr(S_RMS_O) = fl;
    } else {
        const uint32_t osrc = get_read_ptr(ocb);
        const uint32_t idst = A + L1_IN0;
        if (c.x + 1 < NCOL) wait_ge(S_RTOK, ++st.rtok);
        for (uint32_t r = 0; r < RPB; ++r) {
            const uint32_t d_a = idst + (r * L_D + c0) * tb;
            noc_async_write_multicast_loopback_src(
                osrc + r * n_own * tb, mcast_addr(c.rowx0, ry, c.rowx1, ry, d_a), n_own * tb, NCOL, false);
        }
        noc_async_writes_flushed();
        if (c.x > 5) inc_w(cra(C_NOCX0 + c.x - 1), ry, S_RTOK);
        cb_pop_front(ocb, nout);
    }
}

FORCE_INLINE void pop_rms_o_west(const Core& c, bool out_bfp8) {
    if (c.y < NB && c.x < 5) {
        const uint32_t n_own = split_we_n(L_DQ, c.x) * 4;
        cb_pop_front(out_bfp8 ? CB_O8 : CB_O16, RPB * n_own);
    }
}

// Dual-NoC East-subhalf L1 CB_HOWN -> L1_IN0 (CB_HOWN already waited in Op D -> 100% PACK-complete!)
R2_HOT void load_l1_h_half_east(const Core& c, bool half1, uint32_t A, BState& st) {
    if (c.y >= NB) return;
    const uint32_t c_lo = half1 ? 5u : 0u;
    const uint32_t c_mid = half1 ? 8u : 2u;  // East sub-half: [c_mid, c_hi)
    const uint32_t c_hi = half1 ? NCOL : 5u;
    const uint32_t kt = half1 ? L_DN_K1 : L_DN_K0;
    const uint32_t pn = 2 * split_we_n(L_GU_Q, c.x);  // 54

    if (c.x >= c_mid && c.x < c_hi) {
        const uint32_t src = get_read_ptr(CB_HOWN);
        const uint32_t k0 = (c.x - c_lo) * pn;
        const uint32_t dst = A + L1_IN0;
        const uint32_t ry = c.nocy[c.y];
        if (c.x + 1 < c_hi) wait_ge(S_HTOK, ++st.htok);
        for (uint32_t r = 0; r < RPB; ++r) {
            const uint32_t s_a = src + r * pn * T8;
            const uint32_t d_a = dst + (r * kt + k0) * T8;
            noc_async_write_multicast_loopback_src(s_a, mcast_addr(c.rowx0, ry, c.rowx1, ry, d_a), pn * T8, NCOL, false);
        }
        noc_async_writes_flushed();
        if (c.x > c_mid) inc_w(cra(C_NOCX0 + c.x - 1), ry, S_HTOK);
    }
}

// Dual-NoC East (x >= 5, NoC-1) CTX_V -> bf16 L1_IN0 loader
R2_HOT void load_ctx_in0_east(const Core& c, uint32_t A, BState& st) {
    if (c.y >= NB || c.x < 5) return;
    const uint32_t c0 = split_we_0(L_DQ, c.x) * 4;
    const uint32_t cn = split_we_n(L_DQ, c.x) * 4;
    const auto acc = bdram_t(C_CTX_V, T16);
    const uint32_t dst = A + L1_IN0;
    const uint32_t r0 = c.y * RPB;
    for (uint32_t r = 0; r < RPB; ++r) {
        const uint32_t row = (r0 + r < PT) ? (r0 + r) : (PT - 1);
        for (uint32_t ci = 0; ci < cn; ++ci) {
            noc_async_read_page(row * L_D + c0 + ci, acc, dst + (r * L_D + c0 + ci) * T16);
        }
    }
    noc_async_read_barrier();
    const uint32_t ry = c.nocy[c.y];
    if (c.x + 1 < NCOL) wait_ge(S_RTOK, ++st.rtok);
    for (uint32_t r = 0; r < RPB; ++r) {
        const uint32_t a = dst + (r * L_D + c0) * T16;
        noc_async_write_multicast(a, mcast_addr(c.rowx0, ry, c.rowx1, ry, a), cn * T16, NCOL - 1, false);
    }
    noc_async_writes_flushed();
    if (c.x > 5) inc_w(cra(C_NOCX0 + c.x - 1), ry, S_RTOK);
}

R2_HOT void run_qkv_brisc(const Core& c, uint32_t l, bool kv_only, uint32_t A) {
    const uint32_t ng = kv_only ? L_KV13_Q : L_NQKV_Q;
    const uint32_t h0 = split_we_0(ng, c.x);
    const uint32_t nh = split_we_n(ng, c.x);
    const uint32_t r0 = c.y * RPB;
    const auto bacc = bdram_r(C_BVEC, 64);
    const auto ktacc = bdram_t(C_KTAB, T16);
    const auto qacc = bdram_t(C_Q_V, T16);
    const auto ksacc = bdram_t(C_KS_V, T16);
    const auto kacc = bdram_t(C_K_ALL, T8);
    const auto vacc = bdram_t(C_V_ALL, T8);

    cb_point(CB_BIAS, A + L1_BIAS, 16, T16);
    cb_point(CB_TD, A + L1_TD, 16, T16);
    cb_point(CB_O16, A + L1_QO16, 16, T16);
    cb_point(CB_O8, A + L1_QO8, 16, T8);

    const uint32_t bv_base = A + L1_BV_STAGE;
    for (uint32_t hi = 0; hi < nh; ++hi) {
        const uint32_t h = h0 + hi;
        if (!kv_only && h < L_HQ) {
            for (uint32_t d = 0; d < L_HD; ++d)
                noc_async_read_page(l * BV_LAY + BV_BQ + h * L_HD + d, bacc, bv_base + (hi * L_HD + d) * 64);
        } else if ((!kv_only && h >= L_HQ + L_HKV) || (kv_only && h >= L_HKV)) {
            const uint32_t vh = kv_only ? (h - L_HKV) : (h - L_HQ - L_HKV);
            const uint32_t v_off = kv_only ? BV_L13_V : (l * BV_LAY + BV_BV);
            for (uint32_t d = 0; d < L_HD; ++d)
                noc_async_read_page(v_off + vh * L_HD + d, bacc, bv_base + (hi * L_HD + d) * 64);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t hi = 0; hi < nh; ++hi) {
        const uint32_t h = h0 + hi;
        const bool is_q = (!kv_only && h < L_HQ);
        const bool is_k = kv_only ? (h < L_HKV) : (h >= L_HQ && h < L_HQ + L_HKV);
        if (is_q) {
            cb_reserve_back(CB_BIAS, L_HD);
            const uint32_t wr = get_write_ptr(CB_BIAS);
            for (uint32_t d = 0; d < L_HD; ++d) expand_row0(bv_base + (hi * L_HD + d) * 64, wr + d * T16);
            cb_push_back(CB_BIAS, L_HD);

            cb_wait_front(CB_O16, RPB * L_HD);
            const uint32_t ob = get_read_ptr(CB_O16);
            for (uint32_t r = 0; r < RPB; ++r) {
                if (r0 + r < PT) {
                    for (uint32_t d = 0; d < L_HD; ++d)
                        noc_async_write_page((h * PT + r0 + r) * L_HD + d, qacc, ob + (r * L_HD + d) * T16);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_O16, RPB * L_HD);
        } else if (is_k) {
            const uint32_t g = kv_only ? h : (h - L_HQ);
            const uint32_t ntd = kv_only ? (RPB * L_HD) : (2 * RPB * L_HD);
            cb_reserve_back(CB_TD, ntd);
            const uint32_t wr = get_write_ptr(CB_TD);
            for (uint32_t r = 0; r < RPB; ++r) {
                const uint32_t row = (r0 + r < PT) ? (r0 + r) : (PT - 1);
                const uint32_t pbase = ((l * L_HKV + g) * PT + row) * 8;
                for (uint32_t d = 0; d < L_HD; ++d) {
                    noc_async_read_page(pbase + d, ktacc, wr + (r * L_HD + d) * T16);
                    if (!kv_only) noc_async_read_page(pbase + 4 + d, ktacc, wr + (RPB * L_HD + r * L_HD + d) * T16);
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_TD, ntd);

            cb_wait_front(CB_O8, RPB * L_HD);
            const uint32_t ob8 = get_read_ptr(CB_O8);
            for (uint32_t r = 0; r < RPB; ++r) {
                if (r0 + r < PT) {
                    for (uint32_t d = 0; d < L_HD; ++d)
                        noc_async_write_page(((l * L_HKV + g) * MAX_PT + r0 + r) * L_HD + d, kacc, ob8 + (r * L_HD + d) * T8);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_O8, RPB * L_HD);

            if (!kv_only) {
                cb_wait_front(CB_O16, RPB * L_HD);
                const uint32_t ob16 = get_read_ptr(CB_O16);
                for (uint32_t r = 0; r < RPB; ++r) {
                    if (r0 + r < PT) {
                        for (uint32_t d = 0; d < L_HD; ++d)
                            noc_async_write_page((g * PT + r0 + r) * L_HD + d, ksacc, ob16 + (r * L_HD + d) * T16);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, RPB * L_HD);
            }
        } else {
            const uint32_t g = kv_only ? (h - L_HKV) : (h - L_HQ - L_HKV);
            cb_reserve_back(CB_BIAS, L_HD);
            const uint32_t wr = get_write_ptr(CB_BIAS);
            for (uint32_t d = 0; d < L_HD; ++d) expand_row0(bv_base + (hi * L_HD + d) * 64, wr + d * T16);
            cb_push_back(CB_BIAS, L_HD);

            cb_wait_front(CB_O8, RPB * L_HD);
            const uint32_t ob8 = get_read_ptr(CB_O8);
            for (uint32_t r = 0; r < RPB; ++r) {
                if (r0 + r < PT) {
                    for (uint32_t d = 0; d < L_HD; ++d)
                        noc_async_write_page(((l * L_HKV + g) * MAX_PT + r0 + r) * L_HD + d, vacc, ob8 + (r * L_HD + d) * T8);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_O8, RPB * L_HD);
        }
    }
}

// Dual-NoC 50/50 Causal Attention BRISC: slot==0 reads & 2D-mcasts V8 on NoC-1 || NCRISC KS on NoC-0!
R2_HOT void run_attn_brisc(const Core& c, uint32_t l, uint32_t A, uint32_t gop) {
    if (c.y >= 8) return;
    const uint32_t g = c.y >> 1;
    const uint32_t slot = (c.y & 1u) * NCOL + c.x;
    const uint32_t kv_tiles = PT * L_HD;
    const uint32_t fl = (gop << 16) + 1;

    if (slot == 0) {
        const auto vacc = bdram_t(C_V_ALL, T8);
        const uint32_t vb = A + L1_ATT_V8;
        for (uint32_t t = 0; t < PT; ++t) {
            for (uint32_t d = 0; d < L_HD; ++d) {
                noc_async_read_page(((l * L_HKV + g) * MAX_PT + t) * L_HD + d, vacc, vb + (t * L_HD + d) * T8);
            }
        }
        noc_async_read_barrier();
        const uint32_t ndst = 2 * NCOL - 1;
        noc_async_write_multicast(vb, mcast_addr(c.kvx0, c.kvy0, c.kvx1, c.kvy1, vb), kv_tiles * T8, ndst, false);
        noc_async_write_barrier();
        *s_ptr(S_SRC_KV) = fl;
        noc_semaphore_set_multicast(s_addr(S_SRC_KV), mcast_addr(c.kvx0, c.kvy0, c.kvx1, c.kvy1, s_addr(S_KV_RDY)), ndst);
        noc_async_writes_flushed();
        *s_ptr(S_KV_RDY) = fl;
        asm volatile("fence" ::: "memory");
    }
    if (slot >= 21) return;
    const uint32_t lh = slot / 3;
    const uint32_t h = g * L_GQA + lh;
    const uint32_t qg = slot % 3;
    const uint32_t r0 = attn_r0(PT, qg);
    const uint32_t r1 = attn_r1(PT, qg);
    const uint32_t nr = r1 - r0;

    cb_point(CB_Q, A + L1_ATT_Q, nr * L_HD, T16);
    cb_reserve_back(CB_Q, nr * L_HD);
    const auto qacc = bdram_t(C_Q_V, T16);
    const uint32_t qb = get_write_ptr(CB_Q);
    for (uint32_t r = 0; r < nr; ++r)
        for (uint32_t d = 0; d < L_HD; ++d)
            noc_async_read_page((h * PT + r0 + r) * L_HD + d, qacc, qb + (r * L_HD + d) * T16);
    noc_async_read_barrier();
    cb_push_back(CB_Q, nr * L_HD);

    wait_ge(S_KV_RDY0, fl);
    cb_point(CB_KS, A + L1_ATT_KS, kv_tiles, T16);
    cb_reserve_back(CB_KS, kv_tiles); cb_push_back(CB_KS, kv_tiles);
    wait_ge(S_KV_RDY, fl);
    cb_point(CB_V8, A + L1_ATT_V8, kv_tiles, T8);
    cb_reserve_back(CB_V8, kv_tiles); cb_push_back(CB_V8, kv_tiles);

    cb_point(CB_O16, A + L1_ATT_O16, nr * L_HD, T16);
    cb_wait_front(CB_O16, nr * L_HD);
    const uint32_t ob = get_read_ptr(CB_O16);
    const auto ctx_acc = bdram_t(C_CTX_V, T16);
    for (uint32_t r = 0; r < nr; ++r)
        for (uint32_t d = 0; d < L_HD; ++d)
            noc_async_write_page((r0 + r) * L_D + h * L_HD + d, ctx_acc, ob + (r * L_HD + d) * T16);
    noc_async_writes_flushed();
    cb_pop_front(CB_O16, nr * L_HD);
}

}  // namespace

void kernel_main() {
    Core c;
    load_core(c);
    const uint32_t A = cbase(CB_ARENA);
    BState st;
    boot(c, A);

    uint32_t gop = 0;

    // Step 0: Op EMBED + Dual-NoC Fused Layer-0 input_layernorm -> bf16 L1_IN0
    if (c.y < NB) {
        run_embed_brisc(c, A);
        fused_rms_brisc(c, 0, false, A, gop, st, false);
    }
    op_end(c, gop);
    pop_rms_o_west(c, false);

    for (uint32_t l = 0; l < L_FULL; ++l) {
        // Op A: MM_QKV
        if (c.y == WF_Y) {
            feed_w_mcast(MM_QKV, c, A, gop, st);
        } else if (c.y < NB) {
            run_qkv_brisc(c, l, false, A);
            mbar(c, st);
        } else {
            mbar(c, st);
        }
        op_end(c, gop);

        // Op B: Dual-NoC 50/50 W_ATTN
        run_attn_brisc(c, l, A, gop);
        op_end(c, gop);

        // Op C0: Dual-NoC C_CTX_V -> bf16 L1_IN0
        load_ctx_in0_east(c, A, st);
        op_end(c, gop);

        // Op C1: MM_O + Dual-NoC Fused post_attention_layernorm -> bfp8 L1_IN0!
        if (c.y == WF_Y) {
            feed_w_mcast(MM_O, c, A, gop, st);
        } else if (c.y < NB) {
            fused_rms_brisc(c, 2 * l + 1, true, A, gop, st, true);
        } else {
            mbar(c, st);
        }
        op_end(c, gop);
        pop_rms_o_west(c, true);

        // Op D: MM_GU (piece=28, bfp8 in0!) -> L1 CB_HOWN (wait CB_HOWN before op_end so TRISC2 PACK is 100% done!)
        if (c.y == WF_Y) {
            feed_w_mcast(MM_GU, c, A, gop, st);
        } else {
            mbar(c, st);
            if (c.y < NB) {
                cb_wait_front(CB_HOWN, RPB * 2 * split_we_n(L_GU_Q, c.x));
            }
        }
        op_end(c, gop);

        // Op E0: Dual-NoC Half-0 H (cols 0..1 NoC-0 || cols 4..2 NoC-1) -> bfp8 L1_IN0
        load_l1_h_half_east(c, false, A, st);
        op_end(c, gop);

        // Op E1: MM_DOWN0 (K=270, pc=18, nq=15)
        if (c.y == WF_Y) {
            feed_w_mcast(MM_DOWN0, c, A, gop, st);
        } else {
            mbar(c, st);
        }
        op_end(c, gop);

        // Op E2: Dual-NoC Half-1 H (cols 5..7 NoC-0 || cols 10..8 NoC-1) -> bfp8 L1_IN0
        load_l1_h_half_east(c, true, A, st);
        op_end(c, gop);
        if (c.y < NB) {
            cb_pop_front(CB_HOWN, RPB * 2 * split_we_n(L_GU_Q, c.x));
        }

        // Op E3: MM_DOWN1 (K=324, pc=18, nq=18) + Dual-NoC Fused input_layernorm(l+1) -> bf16 L1_IN0!
        if (c.y == WF_Y) {
            feed_w_mcast(MM_DOWN1, c, A, gop, st);
        } else if (c.y < NB) {
            fused_rms_brisc(c, 2 * l + 2, false, A, gop, st, true);
        } else {
            mbar(c, st);
        }
        op_end(c, gop);
        pop_rms_o_west(c, false);
    }

    // Layer 13: K/V ONLY
    if (c.y == WF_Y) {
        feed_w_mcast(MM_KV13, c, A, gop, st);
    } else if (c.y < NB) {
        run_qkv_brisc(c, L_FULL, true, A);
        mbar(c, st);
    } else {
        mbar(c, st);
    }
    op_end(c, gop);
}
