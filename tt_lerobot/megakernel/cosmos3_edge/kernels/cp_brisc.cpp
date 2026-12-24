// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3E_PREFIX) v2 BRISC (NoC 1):
//   - Row 9 (WF_Y=9): pure NoC-1 vertical column weight multicast -> mbar!
//   - Rows 0..PT-1: ALL output bursts execute AFTER mbar (100% collision-free NoC-1!)
#include "api/dataflow/dataflow_api.h"
#include "cp_defs.hpp"

using namespace c3e;
using namespace cp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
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
    const uint32_t ya = c.nocy[0], yb = c.nocy[PT - 1];
    c.y_lo = (ya < yb) ? ya : yb;
    c.y_hi = (ya < yb) ? yb : ya;
    c.qkv_pack = rta(R_QKV_PACK);
}

struct BState {
    uint32_t wbase[10] = {};
    uint32_t wf_base = 0;
    uint32_t mgen = 0;
    uint32_t rtok = 0;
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
            wait_credits(S_W_RDY0, PT, st.wbase, j + 1);
            const uint32_t s_src = S_SRC_W0 + (j & 7u);
            noc_async_write_multicast(
                A + (j & 7u) * FEED_SLOT_STRIDE,
                mcast_addr(c.colx, c.y_lo, c.colx, c.y_hi, dst + slot * pb), pb, PT, true);
            *s_ptr(s_src) = (gop << 16) + j + 1;
            noc_semaphore_set_multicast(
                s_addr(s_src), mcast_addr(c.colx, c.y_lo, c.colx, c.y_hi, s_addr(S_W_VAL)), PT);
            if ((j & 3u) == 3u || j + 1 == pages) {
                noc_async_writes_flushed();
                asm volatile("fence" ::: "memory");
                *s_ptr(S_WF_CONS) = st.wf_base + j + 1;
            }
            if (++slot == sp.w_slots) slot = 0;
        }
        st.wf_base += pages;
        for (uint32_t r = 0; r < PT; ++r) st.wbase[r] += pages;
    }
    mbar(c, st);
}

// Zero-collision right-to-left (NOC_1 flow) token-chained row multicast!
FORCE_INLINE void row_mcast_chained(
    const Core& c, uint32_t n_senders, uint32_t src, uint32_t bytes, BState& st) {
    const uint32_t ry = c.nocy[c.y];
    if (c.x + 1 < n_senders) {
        wait_ge(S_RTOK, ++st.rtok);
    }
    noc_async_write_multicast(src, mcast_addr(c.rowx0, ry, c.rowx1, ry, src), bytes, NCOL - 1, false);
    noc_async_writes_flushed();
    if (c.x > 0) {
        inc_w(cra(C_NOCX0 + c.x - 1), ry, S_RTOK);
    }
}

// Lock-free 11-way row RMSNorm stat multicast + XN_U row-multicast into L1_IN0_D (ZERO path-reserve contention!)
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
    if (c.x + 1 < NCOL) {
        wait_ge(S_RTOK, ++st.rtok);
    }
    *s_ptr(S_RX0 + c.x) = fl;
    mcast_flag(c.rowx0, ry, c.rowx1, ry, NCOL - 1, stat_addr, stat_addr, T32, S_SRC_R, S_RX0 + c.x, fl);
    if (c.x > 0) {
        inc_w(cra(C_NOCX0 + c.x - 1), ry, S_RTOK);
    }
    cb_pop_front(CB_STAT, 1);

    cb_point(CB_O16, A + L1_IN0_D + c0 * T16, n_own, T16);
    cb_wait_front(CB_O16, n_own);
    row_mcast_chained(c, NCOL, get_read_ptr(CB_O16), n_own * T16, st);
    cb_pop_front(CB_O16, n_own);
}

// W_QKV BRISC: wait ALL outputs in CB_O16/CB_O8 -> mbar -> ZERO-COLLISION burst to L1_Q, L1_KV, K_ALL, V_ALL!
C3_HOT void qkv_write(const Core& c, uint32_t l, uint32_t A, BState& st) {
    const MmSpec sp = mm_spec(MM_QKV, c.x);
    const bool last_l = (l + 1 == N_LAYERS);
    uint32_t n16 = 0, n8 = 0;
    for (uint32_t s = 0; s < sp.np; ++s) {
        const uint32_t code = (c.qkv_pack >> (6 * s)) & 63u;
        if (code < H_Q) {
            if (!last_l) n16 += 4;
        } else if (code < H_Q + H_KV) {
            n8 += last_l ? 4u : 8u;
        } else {
            n8 += 4;
        }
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

    const uint32_t ry = c.nocy[c.y];
    const uint32_t kv_layer_off = l * MAX_PT * NKV_T;
    uint32_t b16 = (n16 > 0) ? get_read_ptr(CB_O16) : 0u;
    uint32_t b8 = (n8 > 0) ? get_read_ptr(CB_O8) : 0u;
    uint32_t o16_i = 0, o8_i = 0;

    for (uint32_t s = 0; s < sp.np; ++s) {
        const uint32_t code = (c.qkv_pack >> (6 * s)) & 63u;
        if (code < H_Q) {
            if (!last_l) {
                const uint32_t g = code >> 1;
                const uint32_t hh = code & 1u;
                const uint32_t gx = cra(C_NOCX0 + g);
                const uint32_t l1 = b16 + o16_i * T16;
                noc_async_write(l1, get_noc_addr(gx, ry, A + L1_Q + hh * 4 * T16), 4 * T16);
                o16_i += 4;
            }
        } else if (code < H_Q + H_KV) {
            const uint32_t g = code - H_Q;
            const uint32_t gx = cra(C_NOCX0 + g);
            if (!last_l) {
                const uint32_t l1 = b8 + o8_i * T8;
                for (uint32_t r = 0; r < PT; ++r) {
                    const uint32_t dy = c.nocy[r];
                    for (uint32_t d = 0; d < HD_T; ++d) {
                        noc_async_write(l1 + d * T8, get_noc_addr(gx, dy, A + L1_KV + (d * PT + c.y) * T8), T8);
                    }
                }
                o8_i += 4;
            }
            const uint32_t l1g = b8 + o8_i * T8;
            for (uint32_t d = 0; d < HD_T; ++d) {
                wrp(C_K_ALL, T8, kv_layer_off + (g * HD_T + d) * MAX_PT + c.y, l1g + d * T8);
            }
            o8_i += 4;
        } else {
            const uint32_t g = code - H_Q - H_KV;
            const uint32_t gx = cra(C_NOCX0 + g);
            const uint32_t l1 = b8 + o8_i * T8;
            for (uint32_t d = 0; d < HD_T; ++d) {
                wrp(C_V_ALL, T8, kv_layer_off + (g * MAX_PT + c.y) * HD_T + d, l1 + d * T8);
            }
            if (!last_l) {
                for (uint32_t r = 0; r < PT; ++r) {
                    noc_async_write(
                        l1, get_noc_addr(gx, c.nocy[r], A + L1_KV + (PT * HD_T + c.y * HD_T) * T8), HD_T * T8);
                }
            }
            o8_i += 4;
        }
    }
    noc_async_writes_flushed();
    if (n16 > 0) cb_pop_front(CB_O16, n16);
    if (n8 > 0) cb_pop_front(CB_O8, n8);
}

C3_HOT void attn_write(const Core& c, uint32_t A, BState& st) {
    if (c.x >= H_KV) return;
    cb_point(CB_O16, A + L1_IN0_D + c.x * (GQA * HD_T) * T16, GQA * HD_T, T16);
    cb_wait_front(CB_O16, GQA * HD_T);
    row_mcast_chained(c, H_KV, get_read_ptr(CB_O16), GQA * HD_T * T16, st);
    cb_pop_front(CB_O16, GQA * HD_T);
}

C3_HOT void up_write(const Core& c, uint32_t A, BState& st) {
    const MmSpec sp = mm_spec(MM_UP, c.x);
    const uint32_t ntot = 4 * sp.np;
    if (ntot > 0) {
        cb_point(CB_O8, A + L1_HG + 4 * sp.p0 * T8, ntot, T8);
        cb_wait_front(CB_O8, ntot);
    }
    mbar(c, st);
    if (ntot == 0) return;
    row_mcast_chained(c, NCOL, get_read_ptr(CB_O8), ntot * T8, st);
    cb_pop_front(CB_O8, ntot);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    boot(c);

    const uint32_t A = cbase(CB_ARENA);
    BState st;
    uint32_t gop = 0;

    // Op 0: W_EMBED + fused L0 RMSNorm (no WF_Y weight mcast -> no mbar needed)
    if (c.y < PT) fused_rms_brisc(c, A + OFF_EMB_R, A, gop, st, false);
    op_end(c, gop);

    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        // 1. W_QKV
        if (c.y < PT) qkv_write(c, l, A, st);
        else if (c.y == WF_Y) feed_w_mcast(MM_QKV, c, A, gop, st);
        else mbar(c, st);
        op_end(c, gop);
        if (l + 1 == N_LAYERS) break;

        // 2. W_ATTN
        if (c.y < PT) attn_write(c, A, st);
        op_end(c, gop);

        // 3. W_O + fused RMS2
        if (c.y < PT) fused_rms_brisc(c, A + OFF_WO_R, A, gop, st, true);
        else if (c.y == WF_Y) feed_w_mcast(MM_O, c, A, gop, st);
        else mbar(c, st);
        op_end(c, gop);

        // 4. W_UP
        if (c.y < PT) up_write(c, A, st);
        else if (c.y == WF_Y) feed_w_mcast(MM_UP, c, A, gop, st);
        else mbar(c, st);
        op_end(c, gop);

        // 5. W_DOWN + fused RMS1
        if (c.y < PT) fused_rms_brisc(c, A + OFF_WD_R, A, gop, st, true);
        else if (c.y == WF_Y) feed_w_mcast(MM_DOWN, c, A, gop, st);
        else mbar(c, st);
        op_end(c, gop);
    }

    noc_async_full_barrier();
}
