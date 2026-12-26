// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (W05_VISION) BRISC (NoC 1):
//   - Row 9 (WF_Y = 9): pure NoC-1 vertical column weight multicast -> mbar!
//   - Compute rows: Dual-NoC East (NoC-1) for DRAM-in0, 2-Half L1 H_own, AND Fused RMSNorm;
//   - Dual-NoC 50/50 Attention (BRISC NoC-1 reads Q[nqr/2..nqr-1] + V || NCRISC NoC-0 reads Q[0..nqr/2-1] + K)!
#include "api/dataflow/dataflow_api.h"
#include "wv_defs.hpp"

using namespace w05;
using namespace wv;

namespace {

constexpr uint32_t OFF_O = get_compile_time_arg_val(CT_OFF_O);
constexpr uint32_t OFF_GU = get_compile_time_arg_val(CT_OFF_GU);
constexpr uint32_t OFF_DOWN0 = get_compile_time_arg_val(CT_OFF_DOWN0);
constexpr uint32_t OFF_DOWN1 = get_compile_time_arg_val(CT_OFF_DOWN1);
constexpr uint32_t OFF_M2 = get_compile_time_arg_val(CT_OFF_M2);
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
    uint32_t nocy[GRID_Y];
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

W5_OS void load_core(Core& c) {
    c.x = rta(R_X); c.y = rta(R_Y); c.lin = rta(R_LIN);
    c.hubx = rta(R_HUBX); c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX); c.rowx0 = rta(R_ROWX0); c.rowx1 = rta(R_ROWX1);
    c.gx0 = rta(R_GX0); c.gy0 = rta(R_GY0); c.gx1 = rta(R_GX1); c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
}

struct BState {
    uint32_t wbase[V_NB] = {};
    uint32_t wf_base = 0;
    uint32_t mgen = 0;
    uint32_t rbar = 0;
    uint32_t rtok = 0;
    uint32_t htok = 0;
    uint32_t att_go = 0;
    uint32_t att_k = 0;
};

W5_OS void boot(const Core& c, uint32_t A) {
    for (uint32_t w = 0; w < S_WORDS; ++w) *s_ptr(w) = 0;
    volatile tt_l1_ptr uint32_t* bp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + L1_BIAS);
    for (uint32_t i = 0; i < (8 * T16) / 4; ++i) bp[i] = 0;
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

W5_HOT void mbar(const Core& c, BState& st) {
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

W5_HOT void op_end(const Core& c, uint32_t& gop) {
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

W5_HOT void feed_w_mcast(uint32_t which, const Core& c, uint32_t A, uint32_t gop, BState& st, bool do_mbar = true) {
    const MmSpec sp = mm_spec(which, c.x, OFF_O, OFF_GU, OFF_DOWN0, OFF_DOWN1, OFF_M2);
    const uint32_t pages = sp.np * sp.sub * sp.nq;
    if (pages > 0) {
        const uint32_t pb = sp.pb;
        const uint32_t dst = A + sp.dst_off;
        const uint32_t ya = c.nocy[0], yb = c.nocy[sp.nb - 1];
        const uint32_t y_lo = (ya < yb) ? ya : yb;
        const uint32_t y_hi = (ya < yb) ? yb : ya;
        uint32_t slot = 0;
        for (uint32_t j = 0; j < pages; ++j) {
            wait_ge(S_WF_PROD, st.wf_base + j + 1);
            wait_credits(S_W_RDY0, sp.nb, st.wbase, j + 1);
            const uint32_t s_src = S_SRC_W0 + (j & 7u);
            noc_async_write_multicast(
                A + (j & 7u) * FEED_SLOT_STRIDE,
                mcast_addr(c.colx, y_lo, c.colx, y_hi, dst + slot * pb), pb, sp.nb, true);
            *s_ptr(s_src) = (gop << 16) + j + 1;
            noc_semaphore_set_multicast(
                s_addr(s_src), mcast_addr(c.colx, y_lo, c.colx, y_hi, s_addr(S_W_VAL)), sp.nb);
            if ((j & 3u) == 3u || j + 1 == pages) {
                noc_async_writes_flushed();
                asm volatile("fence" ::: "memory");
                *s_ptr(S_WF_CONS) = st.wf_base + j + 1;
            }
            if (++slot == sp.w_slots) slot = 0;
        }
        st.wf_base += pages;
        for (uint32_t r = 0; r < sp.nb; ++r) st.wbase[r] += pages;
    }
    if (do_mbar) mbar(c, st);
}

W5_HOT void load_dram_in0_east(
    const Core& c, uint32_t dram_arg, uint32_t nb, uint32_t rpb, uint32_t kt, uint32_t tb, uint32_t A, BState& st) {
    if (c.y >= nb || c.x < 5) return;
    const uint32_t k0 = split_we_0(kt, c.x);
    const uint32_t kn = split_we_n(kt, c.x);
    const auto acc = bdram_t(dram_arg, tb);
    const uint32_t dst = A + L1_IN0;
    const uint32_t r0 = c.y * rpb;
    if (kn > 0) {
        for (uint32_t r = 0; r < rpb; ++r) {
            for (uint32_t ki = 0; ki < kn; ++ki) {
                noc_async_read_page((r0 + r) * kt + k0 + ki, acc, dst + (r * kt + k0 + ki) * tb);
            }
        }
        noc_async_read_barrier();
    }
    const uint32_t ry = c.nocy[c.y];
    if (c.x + 1 < NCOL) wait_ge(S_RTOK, ++st.rtok);
    if (kn > 0) {
        for (uint32_t r = 0; r < rpb; ++r) {
            const uint32_t a = dst + (r * kt + k0) * tb;
            noc_async_write_multicast(a, mcast_addr(c.rowx0, ry, c.rowx1, ry, a), kn * tb, NCOL - 1, false);
        }
        noc_async_writes_flushed();
    }
    if (c.x > 5) inc_w(cra(C_NOCX0 + c.x - 1), ry, S_RTOK);
}

W5_HOT void load_l1_h_half_east(const Core& c, bool half1, uint32_t A, BState& st) {
    if (c.y >= V_NB) return;
    const uint32_t c_mid = half1 ? 8u : 2u;
    const uint32_t c_hi = half1 ? NCOL : 5u;
    if (c.x < c_mid || c.x >= c_hi) return;
    const uint32_t kt = half1 ? V_DN_K1 : V_DN_K0;
    const uint32_t pn = split_we_n(V_I, c.x);
    const uint32_t k0 = split_we_0(V_I, c.x) - (half1 ? V_DN_K0 : 0u);
    const uint32_t src = get_read_ptr(CB_HOWN);
    const uint32_t dst = A + L1_IN0;
    const uint32_t ry = c.nocy[c.y];
    if (c.x + 1 < c_hi) wait_ge(S_HTOK, ++st.htok);
    for (uint32_t r = 0; r < V_RPB; ++r) {
        const uint32_t s_a = src + r * pn * T8;
        const uint32_t d_a = dst + (r * kt + k0) * T8;
        noc_async_write_multicast_loopback_src(s_a, mcast_addr(c.rowx0, ry, c.rowx1, ry, d_a), pn * T8, NCOL, false);
    }
    noc_async_writes_flushed();
    if (c.x > c_mid) inc_w(cra(C_NOCX0 + c.x - 1), ry, S_HTOK);
}

FORCE_INLINE void load_bvec_row(uint32_t row_idx, uint32_t stage_l1) {
    const auto bacc = bdram_r(C_BVEC, BV_ROW_BYTES);
    noc_async_read_page(row_idx, bacc, stage_l1);
    noc_async_read_barrier();
    invalidate_l1_cache();
}

FORCE_INLINE void push_biases_l1(uint32_t src_l1, uint32_t n_tiles) {
    cb_reserve_back(CB_BIAS, n_tiles);
    const uint32_t wr = get_write_ptr(CB_BIAS);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        expand_row0(src_l1 + i * 64, wr + i * T16);
    }
    cb_push_back(CB_BIAS, n_tiles);
}

W5_HOT void row_bar(const Core& c, uint32_t ry, BState& st) {
    const uint32_t rb = ++st.rbar;
    if (c.x == 5) {
        wait_ge(S_RBAR_ARR, (NCOL - 1) * rb);
        *s_ptr(S_SRC_RBAR) = rb;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_RBAR), mcast_addr(c.rowx0, ry, c.rowx1, ry, s_addr(S_RBAR_GO)), NCOL - 1);
        noc_async_writes_flushed();
    } else {
        inc_w(cra(C_NOCX0 + 5), ry, S_RBAR_ARR);
        wait_ge(S_RBAR_GO, rb);
    }
}

W5_HOT void fused_rms_brisc(const Core& c, uint32_t norm_idx, bool to_dram, uint32_t A, uint32_t gop, BState& st) {
    const uint32_t c0 = split_we_0(V_D, c.x);
    const uint32_t n_own = split_we_n(V_D, c.x);
    const uint32_t ry = c.nocy[c.y];
    const uint32_t fl = (gop << 16) + 1;

    cb_point(CB_STAT, A + L1_RMS_STAT, V_RPB, T32);
    cb_wait_front(CB_STAT, V_RPB);
    mbar(c, st);

    if (c.x < 5) {
        asm volatile("fence" ::: "memory");
        *s_ptr(S_RMS_S) = fl;
        wait_ge(S_RX0, fl);
    } else {
        const uint32_t stat_src = get_read_ptr(CB_STAT);
        const uint32_t stat_dst = A + L1_RMS_R + c.x * V_RPB * T32;
        if (c.x + 1 < NCOL) wait_ge(S_RTOK, ++st.rtok);
        noc_async_write_multicast_loopback_src(stat_src, mcast_addr(c.rowx0, ry, c.rowx1, ry, stat_dst), V_RPB * T32, NCOL, false);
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
    cb_pop_front(CB_STAT, V_RPB);

    cb_point(CB_BIAS, A + L1_BIAS, 8, T16);
    cb_reserve_back(CB_BIAS, n_own);
    const uint32_t wr = get_write_ptr(CB_BIAS);
    const uint32_t gb = cbase(CB_GAM) + norm_idx * 4 * 64;
    for (uint32_t ci = 0; ci < n_own; ++ci) expand_row0(gb + ci * 64, wr + ci * T16);
    cb_push_back(CB_BIAS, n_own);

    const uint32_t nout = V_RPB * n_own;
    cb_point(CB_O16, A + L1_RMS_O16, nout, T16);
    cb_wait_front(CB_O16, nout);
    if (to_dram) {
        const uint32_t osrc = get_read_ptr(CB_O16);
        const auto dst_acc = bdram_t(C_LNQ_OUT, T16);
        const uint32_t r0 = c.y * V_RPB;
        for (uint32_t r = 0; r < V_RPB; ++r) {
            for (uint32_t ci = 0; ci < n_own; ++ci) {
                noc_async_write_page((r0 + r) * V_D + c0 + ci, dst_acc, osrc + (r * n_own + ci) * T16);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, nout);
    } else {
        // Fast 1-row local barrier: all 11 cores on row y finished reading CB_R before writing bf16 XN into L1_IN0!
        row_bar(c, ry, st);
        if (c.x < 5) {
            asm volatile("fence" ::: "memory");
            *s_ptr(S_RMS_O) = fl;
        } else {
            const uint32_t osrc = get_read_ptr(CB_O16);
            const uint32_t idst = A + L1_IN0;
            if (c.x + 1 < NCOL) wait_ge(S_RTOK, ++st.rtok);
            for (uint32_t r = 0; r < V_RPB; ++r) {
                const uint32_t d_a = idst + (r * V_D + c0) * T16;
                noc_async_write_multicast_loopback_src(
                    osrc + r * n_own * T16, mcast_addr(c.rowx0, ry, c.rowx1, ry, d_a), n_own * T16, NCOL, false);
            }
            noc_async_writes_flushed();
            if (c.x > 5) inc_w(cra(C_NOCX0 + c.x - 1), ry, S_RTOK);
            cb_pop_front(CB_O16, nout);
        }
    }
}

FORCE_INLINE void pop_rms_o8_west(const Core& c, uint32_t n_d, bool to_dram) {
    if (!to_dram && c.y < V_NB && c.x < 5) {
        cb_pop_front(CB_O16, V_RPB * n_d);
    }
}

// Dual-NoC 50/50 96-core Attention BRISC
W5_HOT void run_attn_brisc(const Core& c, bool is_full, uint32_t A, BState& st) {
    if (c.lin >= ATT_NCORES) return;
    const uint32_t cam = c.lin / (V_HEADS * ATT_G);
    const uint32_t rem = c.lin % (V_HEADS * ATT_G);
    const uint32_t h = rem / ATT_G;
    const uint32_t grp = rem % ATT_G;
    const uint32_t q0_cam = att_q0_cam(grp);
    const uint32_t nqr = att_nqr(grp);
    const uint32_t q0 = cam * V_M_CAM + q0_cam;
    const uint32_t half_q = nqr >> 1;
    const auto qkv_acc = bdram_t(C_QKV, T8);
    const auto ctx_acc = bdram_t(C_CTX, T8);

    cb_point(CB_Q8, A + L1_ATT_Q8, nqr * V_HD, T8);
    cb_reserve_back(CB_Q8, nqr * V_HD);
    const uint32_t qb = get_write_ptr(CB_Q8);
    for (uint32_t rq = half_q; rq < nqr; ++rq) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            noc_async_read_page((h * V_M + q0 + rq) * V_HD + d, qkv_acc, qb + (rq * V_HD + d) * T8);
        }
    }

    cb_point(CB_O8, A + (is_full ? L1_FA_O8 : L1_WIN_O8), nqr * V_HD, T8);

    if (!is_full) {
        const uint32_t kv_tiles = 2 * nqr * V_HD;
        cb_point(CB_KV8, A + L1_ATT_KV8, kv_tiles, T8);
        cb_reserve_back(CB_KV8, kv_tiles);
        const uint32_t kvb = get_write_ptr(CB_KV8);
        for (uint32_t ki = 0; ki < nqr; ++ki) {
            for (uint32_t d = 0; d < V_HD; ++d) {
                noc_async_read_page(((2 * V_HEADS + h) * V_M + q0 + ki) * V_HD + d, qkv_acc, kvb + (nqr * V_HD + ki * V_HD + d) * T8);
            }
        }
        noc_async_read_barrier();
        wait_ge(S_ATT_K, ++st.att_k);
        cb_push_back(CB_Q8, nqr * V_HD);
        cb_push_back(CB_KV8, kv_tiles);
    } else {
        noc_async_read_barrier();
        wait_ge(S_ATT_K, ++st.att_k);
        cb_push_back(CB_Q8, nqr * V_HD);

        constexpr uint32_t CH_T = 2 * FULL_KC * V_HD;  // 48 tiles/chunk
        cb_point(CB_KV8, A + L1_ATT_KV8, 2 * CH_T, T8);
        const uint32_t cam_base = cam * V_M_CAM;
        for (uint32_t ch = 0; ch < FULL_CH; ++ch) {
            cb_reserve_back(CB_KV8, CH_T);
            const uint32_t kvb = get_write_ptr(CB_KV8);
            *s_ptr(S_ATT_PTR) = kvb;
            asm volatile("fence" ::: "memory");
            *s_ptr(S_ATT_GO) = ++st.att_go;

            const uint32_t kt0 = cam_base + ch * FULL_KC;
            for (uint32_t ki = 0; ki < FULL_KC; ++ki) {
                for (uint32_t d = 0; d < V_HD; ++d) {
                    noc_async_read_page(((2 * V_HEADS + h) * V_M + kt0 + ki) * V_HD + d, qkv_acc, kvb + (FULL_KC * V_HD + ki * V_HD + d) * T8);
                }
            }
            noc_async_read_barrier();
            wait_ge(S_ATT_K, ++st.att_k);
            cb_push_back(CB_KV8, CH_T);
        }
    }

    cb_wait_front(CB_O8, nqr * V_HD);
    const uint32_t ob = get_read_ptr(CB_O8);
    for (uint32_t rq = 0; rq < nqr; ++rq) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            noc_async_write_page((q0 + rq) * V_DCTX + h * V_HD + d, ctx_acc, ob + (rq * V_HD + d) * T8);
        }
    }
    noc_async_writes_flushed();
    cb_pop_front(CB_O8, nqr * V_HD);
}

}  // namespace

void kernel_main() {
    Core c;
    load_core(c);
    const uint32_t A = cbase(CB_ARENA);
    BState st;
    boot(c, A);

    uint32_t gop = 0;
    const uint32_t c0_d = split_we_0(V_D, c.x);
    const uint32_t n_d = split_we_n(V_D, c.x);
    const uint32_t bv_stage = A + L1_BV_STAGE;

    // Step 0: Dual-NoC PIX load into L1_IN0
    load_dram_in0_east(c, C_PIX, V_NB, V_RPB, V_KP, T16, A, st);
    op_end(c, gop);

    // Step 1: MM_PATCH + Dual-NoC Fused norm1(0) -> bf16 L1_IN0
    if (c.y == WF_Y) {
        feed_w_mcast(MM_PATCH, c, A, gop, st);
    } else if (c.y < V_NB) {
        load_bvec_row(V_L * NCOL + c.x, bv_stage);
        cb_point(CB_BIAS, A + L1_BIAS, 8, T16);
        push_biases_l1(bv_stage + BV_OFF_PE, n_d);
        fused_rms_brisc(c, 0, false, A, gop, st);
    } else {
        mbar(c, st);
    }
    op_end(c, gop);
    pop_rms_o8_west(c, n_d, false);

    // 32 ViT blocks (1 single contiguous 2,816 B bias read per layer -> ZERO DRAM bias reads for O, GU, DOWN!)
    for (uint32_t l = 0; l < V_L; ++l) {
        // Op A: MM_QKV + Fused 2D RoPE -> DRAM C_QKV
        if (c.y == WF_Y) {
            feed_w_mcast(MM_QKV, c, A, gop, st, false);
        } else if (c.y < V_NB) {
            load_bvec_row(l * NCOL + c.x, bv_stage);
            const uint32_t u0 = split_we_0(3 * V_HEADS, c.x);
            const uint32_t nu = split_we_n(3 * V_HEADS, c.x);
            cb_point(CB_BIAS, A + L1_BIAS, 6, T16);
            cb_point(CB_O8, A + L1_QKV_O8, 2 * V_RPB * V_HD, T8);
            auto push_qkv_b = [&](uint32_t ui) {
                push_biases_l1(bv_stage + BV_OFF_QKV + ui * V_HD * 64, V_HD);
            };
            if (nu >= 1) push_qkv_b(0);
            if (nu >= 2) push_qkv_b(1);
            const auto qkv_acc = bdram_t(C_QKV, T8);
            const uint32_t r0 = c.y * V_RPB;
            for (uint32_t ui = 0; ui < nu; ++ui) {
                const uint32_t u = u0 + ui;
                cb_wait_front(CB_O8, V_RPB * V_HD);
                const uint32_t ob = get_read_ptr(CB_O8);
                for (uint32_t r = 0; r < V_RPB; ++r) {
                    for (uint32_t d = 0; d < V_HD; ++d) {
                        noc_async_write_page((u * V_M + r0 + r) * V_HD + d, qkv_acc, ob + (r * V_HD + d) * T8);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O8, V_RPB * V_HD);
                if (ui + 2 < nu) push_qkv_b(ui + 2);
            }
        }
        op_end(c, gop);

        // Op B: Dual-NoC 50/50 W_ATTN
        run_attn_brisc(c, ((FULL_MASK >> l) & 1u) != 0, A, st);
        op_end(c, gop);

        // Op C0: Dual-NoC C_CTX -> L1_IN0
        load_dram_in0_east(c, C_CTX, V_NB, V_RPB, V_DCTX, T8, A, st);
        op_end(c, gop);

        // Op C1: MM_O + Dual-NoC Fused norm2(l) -> bf16 L1_IN0
        if (c.y == WF_Y) {
            feed_w_mcast(MM_O, c, A, gop, st);
        } else if (c.y < V_NB) {
            cb_point(CB_BIAS, A + L1_BIAS, 8, T16);
            push_biases_l1(bv_stage + BV_OFF_O, n_d);
            fused_rms_brisc(c, 2 * l + 1, false, A, gop, st);
        } else {
            mbar(c, st);
        }
        op_end(c, gop);
        pop_rms_o8_west(c, n_d, false);

        // Op D: MM_GU -> L1 CB_HOWN (ZERO DRAM bias reads — already resident in L1_BV_STAGE!)
        if (c.y == WF_Y) {
            feed_w_mcast(MM_GU, c, A, gop, st, false);
        } else if (c.y < V_NB) {
            const uint32_t pn = split_we_n(V_I, c.x);
            cb_point(CB_BIAS, A + L1_BIAS, 8, T16);
            for (uint32_t pi = 0; pi < pn; ++pi) {
                push_biases_l1(bv_stage + BV_OFF_GU + 2 * pi * 64, 2);
            }
            cb_wait_front(CB_HOWN, V_RPB * pn);
        }
        op_end(c, gop);

        // Op E0: Dual-NoC Half-0 H -> L1_IN0
        load_l1_h_half_east(c, false, A, st);
        op_end(c, gop);

        // Op E1: MM_DOWN0 (K=50)
        if (c.y == WF_Y) {
            feed_w_mcast(MM_DOWN0, c, A, gop, st, false);
        }
        op_end(c, gop);

        // Op E2: Dual-NoC Half-1 H -> L1_IN0
        load_l1_h_half_east(c, true, A, st);
        op_end(c, gop);
        if (c.y < V_NB) {
            cb_pop_front(CB_HOWN, V_RPB * split_we_n(V_I, c.x));
        }

        // Op E3: MM_DOWN1 (K=60) + Dual-NoC Fused norm1(l+1) / merger.ln_q
        const bool is_last = (l == V_L - 1);
        if (c.y == WF_Y) {
            feed_w_mcast(MM_DOWN1, c, A, gop, st);
        } else if (c.y < V_NB) {
            cb_point(CB_BIAS, A + L1_BIAS, 8, T16);
            push_biases_l1(bv_stage + BV_OFF_DOWN, n_d);
            fused_rms_brisc(c, 2 * l + 2, is_last, A, gop, st);
        } else {
            mbar(c, st);
        }
        op_end(c, gop);
        pop_rms_o8_west(c, n_d, is_last);
    }

    // Op F: NCRISC 80-core 2x2 Merger tile repack (overlap 1-page extra bvec read for M0/M2!)
    if (c.y < M_NB) load_bvec_row(V_L * NCOL + c.x, bv_stage);
    op_end(c, gop);

    // Op G0: Dual-NoC C_MERG_IN -> L1_IN0
    load_dram_in0_east(c, C_MERG_IN, M_NB, M_RPB, M_D, T16, A, st);
    op_end(c, gop);

    // Op G1: MM_M0 + erf GELU -> C_MERG_H
    if (c.y == WF_Y) {
        feed_w_mcast(MM_M0, c, A, gop, st, false);
    } else if (c.y < M_NB) {
        const uint32_t q0 = split_we_0(M_D / 4, c.x);
        const uint32_t nq_m = split_we_n(M_D / 4, c.x);
        cb_point(CB_BIAS, A + L1_BIAS, 8, T16);
        cb_point(CB_O16, A + L1_MERG_O16, 2 * M_RPB * 4, T16);
        const auto dst_acc = bdram_t(C_MERG_H, T16);
        const uint32_t r0 = c.y * M_RPB;
        for (uint32_t qi = 0; qi < nq_m; ++qi) {
            const uint32_t q = q0 + qi;
            push_biases_l1(bv_stage + BV_OFF_M0 + qi * 4 * 64, 4);
            cb_wait_front(CB_O16, M_RPB * 4);
            const uint32_t ob = get_read_ptr(CB_O16);
            for (uint32_t r = 0; r < M_RPB; ++r) {
                for (uint32_t t = 0; t < 4; ++t) {
                    noc_async_write_page((r0 + r) * M_D + q * 4 + t, dst_acc, ob + (r * 4 + t) * T16);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_O16, M_RPB * 4);
        }
    }
    op_end(c, gop);

    // Op H0: Dual-NoC C_MERG_H -> L1_IN0
    load_dram_in0_east(c, C_MERG_H, M_NB, M_RPB, M_D, T16, A, st);
    op_end(c, gop);

    // Op H1: MM_M2 -> C_M2_TILE
    if (c.y == WF_Y) {
        feed_w_mcast(MM_M2, c, A, gop, st, false);
    } else if (c.y < M_NB) {
        const uint32_t q0 = split_we_0(M_OUT / 4, c.x);
        const uint32_t nq_m = split_we_n(M_OUT / 4, c.x);
        cb_point(CB_BIAS, A + L1_BIAS, 8, T16);
        cb_point(CB_O16, A + L1_MERG_O16, 2 * M_RPB * 4, T16);
        const auto dst_acc = bdram_t(C_M2_TILE, T16);
        const uint32_t r0 = c.y * M_RPB;
        for (uint32_t qi = 0; qi < nq_m; ++qi) {
            const uint32_t q = q0 + qi;
            push_biases_l1(bv_stage + BV_OFF_M2 + qi * 4 * 64, 4);
            cb_wait_front(CB_O16, M_RPB * 4);
            const uint32_t ob = get_read_ptr(CB_O16);
            for (uint32_t r = 0; r < M_RPB; ++r) {
                for (uint32_t t = 0; t < 4; ++t) {
                    noc_async_write_page((r0 + r) * M_OUT + q * 4 + t, dst_acc, ob + (r * 4 + t) * T16);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_O16, M_RPB * 4);
        }
    }
    op_end(c, gop);

    // Op I: NCRISC 64-core untilize
    op_end(c, gop);
}
