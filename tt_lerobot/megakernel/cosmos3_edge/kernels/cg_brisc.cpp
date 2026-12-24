// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3E_GEN_DENOISE) v2 BRISC (NoC 1):
//   - Row 9 (WF_Y=9): pure NoC-1 vertical column weight multicast -> mbar!
//   - Rows 0..8: ALL output bursts execute AFTER mbar (100% collision-free NoC-1!)
#include "api/dataflow/dataflow_api.h"
#include "cg_defs.hpp"

using namespace c3e;
using namespace cg;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t NKT = PT + GT;
constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
C3_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_write_page(page, bdram(arg, z), l1);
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
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, hubx, huby, colx, rowx0, rowx1;
    uint32_t gx0, gy0, gx1, gy1, y_lo, y_hi, qkv_pack;
    uint32_t nocy[GRID_Y];
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

C3_OS void load_core(Core& c) {
    c.x = rta(R_X); c.y = rta(R_Y); c.lin = rta(R_LIN);
    c.hubx = rta(R_HUBX); c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX); c.rowx0 = rta(R_ROWX0); c.rowx1 = rta(R_ROWX1);
    c.gx0 = rta(R_GX0); c.gy0 = rta(R_GY0); c.gx1 = rta(R_GX1); c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
    const uint32_t ya = c.nocy[0], yb = c.nocy[GT - 1];
    c.y_lo = (ya < yb) ? ya : yb;
    c.y_hi = (ya < yb) ? yb : ya;
    c.qkv_pack = rta(R_QKV_PACK);
}

struct BState {
    uint32_t wbase[10] = {};
    uint32_t wf_base = 0;
    uint32_t mgen = 0;
    uint32_t rtok = 0;
    uint32_t nc_go = 0;
};

C3_OS void boot(const Core& c) {
    for (uint32_t w = 0; w < S_WORDS; ++w) *s_ptr(w) = 0;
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

// Lightweight BRISC-only 110-core mini-barrier (separates WF_Y=9 NoC-1 weight mcast from output bursts!)
C3_HOT void mbar(const Core& c, BState& st) {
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

C3_HOT void op_end(const Core& c, uint32_t& gop) {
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

// Row 9 (WF_Y=9) pure NoC-1 vertical weight multicast -> mbar!
C3_HOT void feed_w_mcast(uint32_t which, const Core& c, uint32_t A, uint32_t gop, BState& st) {
    const MmSpec sp = mm_spec(which, c.x);
    const uint32_t pages = sp.np * sp.nq;
    if (pages > 0) {
        const uint32_t pb = sp.ct * sp.piece * T8;
        const uint32_t dst = A + sp.dst_off;
        uint32_t slot = 0;
        for (uint32_t j = 0; j < pages; ++j) {
            wait_ge(S_WF_PROD, st.wf_base + j + 1);
            wait_credits(S_W_RDY0, GT, st.wbase, j + 1);
            const uint32_t s_src = S_SRC_W0 + (j & 7u);
            noc_async_write_multicast(
                A + (j & 7u) * FEED_SLOT_STRIDE,
                mcast_addr(c.colx, c.y_lo, c.colx, c.y_hi, dst + slot * pb), pb, GT, true);
            *s_ptr(s_src) = (gop << 16) + j + 1;
            noc_semaphore_set_multicast(
                s_addr(s_src), mcast_addr(c.colx, c.y_lo, c.colx, c.y_hi, s_addr(S_W_VAL)), GT);
            if ((j & 3u) == 3u || j + 1 == pages) {
                noc_async_writes_flushed();
                asm volatile("fence" ::: "memory");
                *s_ptr(S_WF_CONS) = st.wf_base + j + 1;
            }
            if (++slot == sp.w_slots) slot = 0;
        }
        st.wf_base += pages;
        for (uint32_t r = 0; r < GT; ++r) st.wbase[r] += pages;
    }
    mbar(c, st);
}

// Zero-collision right-to-left (NOC_1 flow) token-chained row multicast for East columns (x_lo .. x_hi-1)!
FORCE_INLINE void row_mcast_noc1(
    const Core& c, uint32_t x_lo, uint32_t x_hi, uint32_t src, uint32_t bytes, BState& st) {
    const uint32_t ry = c.nocy[c.y];
    if (c.x + 1 < x_hi) {
        wait_ge(S_RTOK, ++st.rtok);
    }
    noc_async_write_multicast(src, mcast_addr(c.rowx0, ry, c.rowx1, ry, src), bytes, NCOL - 1, false);
    noc_async_writes_flushed();
    if (c.x > x_lo) {
        inc_w(cra(C_NOCX0 + c.x - 1), ry, S_RTOK);
    }
}

// Dual-NoC RMSNorm: West (0..EAST_X-1) via NCRISC NOC_0 || East (NCOL-1..EAST_X) via BRISC NOC_1!
C3_HOT void fused_rms_brisc(const Core& c, uint32_t r_addr, uint32_t A, uint32_t gop, BState& st, bool do_mbar) {
    const uint32_t np = split_we_n(32, c.x);
    const uint32_t n_own = 2 * np;
    const uint32_t c0 = 2 * split_we_0(32, c.x);
    const uint32_t ry = c.nocy[c.y];
    const uint32_t stat_addr = r_addr + c.x * T32;
    const uint32_t fl = (gop << 16) + 1;

    cb_point(CB_STAT, stat_addr, 1, T32);
    cb_wait_front(CB_STAT, 1);
    if (do_mbar) mbar(c, st);
    if (c.x < EAST_X) {
        const uint32_t g1 = ++st.nc_go;
        asm volatile("fence" ::: "memory");
        *s_ptr(S_NC_MCAST) = g1;
        wait_ge(S_NC_STAT, g1);
    } else {
        if (c.x + 1 < NCOL) {
            wait_ge(S_RTOK, ++st.rtok);
        }
        *s_ptr(S_RX0 + c.x) = fl;
        mcast_flag(c.rowx0, ry, c.rowx1, ry, NCOL - 1, stat_addr, stat_addr, T32, S_SRC_R, S_RX0 + c.x, fl);
        if (c.x > EAST_X) {
            inc_w(cra(C_NOCX0 + c.x - 1), ry, S_RTOK);
        }
    }
    cb_pop_front(CB_STAT, 1);

    cb_point(CB_O16, A + L1_IN0_D + c0 * T16, n_own, T16);
    cb_wait_front(CB_O16, n_own);
    if (c.x < EAST_X) {
        const uint32_t g2 = ++st.nc_go;
        asm volatile("fence" ::: "memory");
        *s_ptr(S_NC_MCAST) = g2;
        wait_ge(S_NCDONE, gop + 1);
    } else {
        row_mcast_noc1(c, EAST_X, NCOL, get_read_ptr(CB_O16), n_own * T16, st);
    }
    cb_pop_front(CB_O16, n_own);
}

// Dual-NoC W_QKV: West (0..EAST_X-1) via NCRISC NOC_0 || East (EAST_X..NCOL-1) via BRISC NOC_1!
C3_HOT void qkv_write(const Core& c, uint32_t A, uint32_t gop, BState& st) {
    const MmSpec sp = mm_spec(MM_QKV, c.x);
    uint32_t n16 = 0, n8 = 0;
    for (uint32_t s = 0; s < sp.np; ++s) {
        const uint32_t code = (c.qkv_pack >> (6 * s)) & 63u;
        if (code < H_Q) n16 += 4;
        else n8 += 4;
    }
    if (n16 > 0) {
        cb_point(CB_O16, A + OFF_QKV_O16, n16, T16);
        cb_wait_front(CB_O16, n16);
    }
    if (n8 > 0) {
        cb_point(CB_O8, A + OFF_QKV_O8, n8, T8);
        cb_wait_front(CB_O8, n8);
    }

    mbar(c, st);

    if (c.x < EAST_X) {
        const uint32_t g1 = ++st.nc_go;
        asm volatile("fence" ::: "memory");
        *s_ptr(S_NC_MCAST) = g1;
        wait_ge(S_NCDONE, gop + 1);
    } else {
        const uint32_t ry = c.nocy[c.y];
        const uint32_t b16 = (n16 > 0) ? get_read_ptr(CB_O16) : 0u;
        const uint32_t b8 = (n8 > 0) ? get_read_ptr(CB_O8) : 0u;
        uint32_t o16_i = 0, o8_i = 0;
        for (uint32_t s = 0; s < sp.np; ++s) {
            const uint32_t code = (c.qkv_pack >> (6 * s)) & 63u;
            if (code < H_Q) {
                const uint32_t g = code >> 1;
                const uint32_t hh = code & 1u;
                const uint32_t gx = cra(C_NOCX0 + g);
                const uint32_t l1 = b16 + o16_i * T16;
                noc_async_write(l1, get_noc_addr(gx, ry, A + L1_Q + hh * 4 * T16), 4 * T16);
                o16_i += 4;
            } else if (code < H_Q + H_KV) {
                const uint32_t g = code - H_Q;
                const uint32_t gx = cra(C_NOCX0 + g);
                const uint32_t l1 = b8 + o8_i * T8;
                for (uint32_t r = 0; r < GT; ++r) {
                    const uint32_t dy = c.nocy[r];
                    for (uint32_t d = 0; d < HD_T; ++d) {
                        noc_async_write(l1 + d * T8, get_noc_addr(gx, dy, A + L1_KV + (d * NKT + PT + c.y) * T8), T8);
                    }
                }
                o8_i += 4;
            } else {
                const uint32_t g = code - H_Q - H_KV;
                const uint32_t gx = cra(C_NOCX0 + g);
                const uint32_t l1 = b8 + o8_i * T8;
                for (uint32_t r = 0; r < GT; ++r) {
                    noc_async_write(
                        l1, get_noc_addr(gx, c.nocy[r], A + L1_KV + (NKT * HD_T + (PT + c.y) * HD_T) * T8), HD_T * T8);
                }
                o8_i += 4;
            }
        }
        noc_async_writes_flushed();
    }
    if (n16 > 0) cb_pop_front(CB_O16, n16);
    if (n8 > 0) cb_pop_front(CB_O8, n8);
}

// Dual-NoC W_ATTN CTX_G: cols 0..3 via NCRISC NOC_0 || cols 7..4 via BRISC NOC_1!
C3_HOT void attn_write(const Core& c, uint32_t A, uint32_t gop, BState& st) {
    if (c.x >= H_KV) return;
    cb_point(CB_O16, A + L1_IN0_D + c.x * (GQA * HD_T) * T16, GQA * HD_T, T16);
    cb_wait_front(CB_O16, GQA * HD_T);
    if (c.x < 4) {
        const uint32_t g1 = ++st.nc_go;
        asm volatile("fence" ::: "memory");
        *s_ptr(S_NC_MCAST) = g1;
        wait_ge(S_NCDONE, gop + 1);
    } else {
        row_mcast_noc1(c, 4, H_KV, get_read_ptr(CB_O16), GQA * HD_T * T16, st);
    }
    cb_pop_front(CB_O16, GQA * HD_T);
}

// Dual-NoC W_UP H_G: West (0..EAST_X-1) via NCRISC NOC_0 || East (NCOL-1..EAST_X) via BRISC NOC_1!
C3_HOT void up_write(const Core& c, uint32_t A, uint32_t gop, BState& st) {
    const MmSpec sp = mm_spec(MM_UP, c.x);
    const uint32_t ntot = 4 * sp.np;
    if (ntot > 0) {
        cb_point(CB_O8, A + L1_HG + 4 * sp.p0 * T8, ntot, T8);
        cb_wait_front(CB_O8, ntot);
    }
    mbar(c, st);
    if (ntot == 0) return;
    if (c.x < EAST_X) {
        const uint32_t g1 = ++st.nc_go;
        asm volatile("fence" ::: "memory");
        *s_ptr(S_NC_MCAST) = g1;
        wait_ge(S_NCDONE, gop + 1);
    } else {
        row_mcast_noc1(c, EAST_X, NCOL, get_read_ptr(CB_O8), ntot * T8, st);
    }
    cb_pop_front(CB_O8, ntot);
}

C3_OS void gen_out_write(const Core& c, uint32_t A) {
    if (!is_gen_out_core(c.x, c.y)) return;
    const bool is_act = (c.y == VID_T);
    const uint32_t col = c.x;

    cb_point(CB_O32, A + OFF_GO_O32, 4, T32);
    cb_wait_front(CB_O32, 4);
    const uint32_t l1 = get_read_ptr(CB_O32);
    if (is_act) {
        wrp(C_X_ACT, T32, col, l1 + 0 * T32);
        wrp(C_XL_ACT, T32, col, l1 + 1 * T32);
        wrp(C_M0_ACT, T32, col, l1 + 2 * T32);
        wrp(C_M1_ACT, T32, col, l1 + 3 * T32);
    } else {
        const uint32_t idx = c.y * PATCH_T + col;
        wrp(C_X_VID, T32, idx, l1 + 0 * T32);
        wrp(C_XL_VID, T32, idx, l1 + 1 * T32);
        wrp(C_M0_VID, T32, idx, l1 + 2 * T32);
        wrp(C_M1_VID, T32, idx, l1 + 3 * T32);
    }
    noc_async_writes_flushed();
    cb_pop_front(CB_O32, 4);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    boot(c);

    wait_ge(S_NSTEPS, 1);
    const uint32_t num_steps = s_read(S_NSTEPS);
    const uint32_t A = cbase(CB_ARENA);
    BState st;
    uint32_t gop = 0;

    for (uint32_t step = 0; step < num_steps; ++step) {
        // Op 0: W_GEN_IN + fused L0 RMSNorm
        if (c.y < GT) fused_rms_brisc(c, A + OFF_GI_R, A, gop, st, false);
        op_end(c, gop);

        // 28 Transformer layers (5 ops/layer)
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            // 1. W_QKV
            if (c.y < GT) qkv_write(c, A, gop, st);
            else if (c.y == WF_Y) feed_w_mcast(MM_QKV, c, A, gop, st);
            op_end(c, gop);

            // 2. W_ATTN
            if (c.y < GT) attn_write(c, A, gop, st);
            op_end(c, gop);

            // 3. W_O + fused RMS2
            if (c.y < GT) fused_rms_brisc(c, A + OFF_WO_R, A, gop, st, true);
            else if (c.y == WF_Y) feed_w_mcast(MM_O, c, A, gop, st);
            op_end(c, gop);

            // 4. W_UP
            if (c.y < GT) up_write(c, A, gop, st);
            else if (c.y == WF_Y) feed_w_mcast(MM_UP, c, A, gop, st);
            op_end(c, gop);

            // 5. W_DOWN + fused RMS1 / W_RMS_FIN
            if (c.y < GT) fused_rms_brisc(c, A + OFF_WD_R, A, gop, st, true);
            else if (c.y == WF_Y) feed_w_mcast(MM_DOWN, c, A, gop, st);
            op_end(c, gop);
        }

        // Op 141: W_GEN_OUT
        if (c.y < GT) gen_out_write(c, A);
        op_end(c, gop);
    }

    noc_async_full_barrier();
}
