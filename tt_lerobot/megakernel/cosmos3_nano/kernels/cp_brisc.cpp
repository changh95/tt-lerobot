// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3N_PREFIX) v2 BRISC (NoC 1):
//   - Dual-NoC WF_Y=9: 100% collision-free NoC-1 vertical mcast (~725 GB/s!)
//   - Zero-Multicast-Storm Dual-NoC Bidirectional 1-Hop Ring All-Gathers (-X/-Y half) + DRAM dump of K_ALL!
#include "api/dataflow/dataflow_api.h"
#include "cp_defs.hpp"

using namespace c3n;
using namespace cp;

namespace {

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
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, hubx, huby, colx, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
    uint32_t y_lo, y_hi;
    uint32_t qkv_pack;
    uint32_t nx_neg;
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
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
    c.qkv_pack = rta(R_QKV_PACK);
    const uint32_t ny0 = c.nocy[0], ny1 = c.nocy[PT - 1];
    c.y_lo = (ny0 < ny1) ? ny0 : ny1;
    c.y_hi = (ny0 < ny1) ? ny1 : ny0;
    c.nx_neg = cra(C_NOCX0 + ((c.x == 0) ? (NCOL - 1u) : (c.x - 1u)));
}

constexpr uint32_t OP_WORDS = sizeof(Op) / 4;
constexpr uint32_t LAY_WORDS = sizeof(Lay) / 4;

FORCE_INLINE void take_oplay(Op& o, Lay& L, uint32_t op) {
    wait_ge(S_OPK, op + 1);
    volatile tt_l1_ptr uint32_t* d = s_ptr(S_SHARE);
    uint32_t* s = reinterpret_cast<uint32_t*>(&o);
    for (uint32_t i = 0; i < OP_WORDS; ++i) {
        s[i] = d[i];
    }
    s = reinterpret_cast<uint32_t*>(&L);
    for (uint32_t i = 0; i < LAY_WORDS; ++i) {
        s[i] = d[OP_WORDS + i];
    }
}

struct BState {
    uint32_t wbase[10] = {};
    uint32_t wf_base = 0;
    uint32_t mgen = 0;
    uint32_t rtag = 0;
};

C3_OS void mbar(const Core& c, BState& st) {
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

C3_OS void ring_neg_x(uint32_t seg_mode, const Core& c, uint32_t buf_base, BState& st) {
    const uint32_t tag = ++st.rtag;
    asm volatile("fence" ::: "memory");
    *s_ptr(S_RING_GO) = tag;

    const uint32_t ry = c.nocy[c.y];
    const uint32_t dst_x = c.nx_neg;
    const uint32_t tbase = tag << 4;
    for (uint32_t r = 0; r < RING_NEG; ++r) {
        if (r > 0) {
            wait_ge(S_RN0 + r, tbase + r);
        }
        const uint32_t seg = (c.x + r) % NCOL;
        uint32_t off = 0, bytes = 0;
        if (seg_mode == 0) {
            off = seg * T32;
            bytes = T32;
        } else if (seg_mode == 1) {
            off = (2 * split_we_0(D_T / 2, seg)) * T16;
            bytes = (2 * split_we_n(D_T / 2, seg)) * T16;
        } else if (seg_mode == 2) {
            off = (4 * split_we_0(I_T / 4, seg)) * T8;
            bytes = (4 * split_we_n(I_T / 4, seg)) * T8;
        } else if (seg < H_KV) {
            off = (seg * GQA * HD_T) * T16;
            bytes = (GQA * HD_T) * T16;
        }
        if (bytes) {
            noc_async_write(buf_base + off, get_noc_addr(dst_x, ry, buf_base + off), bytes);
            noc_async_writes_flushed();
        }
        *s_ptr(S_SRC_RN) = tbase + r + 1;
        noc_async_write(s_addr(S_SRC_RN), get_noc_addr(dst_x, ry, s_addr(S_RN0 + r + 1)), 4);
        noc_async_writes_flushed();
    }
    wait_ge(S_RN0 + RING_NEG, tbase + RING_NEG);
}

C3_OS void feed_w_mcast(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t op, BState& st) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, nr = o.nb;
    if (pages > 0) {
        const uint32_t s0 = A + L.stage, dst = A + L.w;
        for (uint32_t j = 0; j < pages; ++j) {
            wait_ge(S_WF_PROD, st.wf_base + j + 1);
            wait_credits(S_W_RDY0, nr, st.wbase, j + 1);
            mcast_flag(
                c.colx, c.y_lo, c.colx, c.y_hi, nr, s0 + (j & 7u) * W_PAGE_BYTES,
                dst + (j % L.w_slots) * W_PAGE_BYTES, W_PAGE_BYTES, S_SRC_W, S_W_VAL, (op << 16) + j + 1);
            asm volatile("fence" ::: "memory");
            *s_ptr(S_WF_CONS) = st.wf_base + j + 1;
        }
        st.wf_base += pages;
        for (uint32_t r = 0; r < nr; ++r) {
            st.wbase[r] += pages;
        }
    }
    mbar(c, st);
}

C3_OS void fused_rms_brisc(const Core& c, const Lay& L, uint32_t A, BState& st, bool do_mbar) {
    const uint32_t n_own = 2 * split_we_n(D_T / 2, c.x);
    const uint32_t c0 = 2 * split_we_0(D_T / 2, c.x);
    const uint32_t stat_addr = A + L.r + c.x * T32;

    cb_point(CB_STAT, stat_addr, 1, T32);
    cb_wait_front(CB_STAT, 1);
    if (do_mbar) {
        mbar(c, st);
    }
    ring_neg_x(0, c, A + L.r, st);
    cb_pop_front(CB_STAT, 1);

    cb_point(CB_O16, A + L1_IN0_D + c0 * T16, n_own, T16);
    cb_wait_front(CB_O16, n_own);
    ring_neg_x(1, c, A + L1_IN0_D, st);
    cb_pop_front(CB_O16, n_own);
}

// W_QKV BRISC: PVEC at t=0 -> mbar -> write K to DRAM K_ALL + L1 (g, y), write Q to L1_Q, then -Y vertical ring!
C3_OS void qkv_write(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t op, BState& st) {
    const uint32_t np = mm_pairs(o, c.x);
    const uint32_t ry = c.nocy[c.y];
    const uint32_t fl = (op << 16) + 1;
    const uint32_t kv_layer_off = o.layer * MAX_PT * NKV_T;
    const bool is_l35 = (o.layer == N_LAYERS - 1);

    if (c.x == NCOL - 1) {
        const uint32_t as = A + L.s16;
        const auto pacc = bdram(C_PVEC, T16);
        const uint32_t w_base = o.layer * (2 * HD_T);
        for (uint32_t d = 0; d < 2 * HD_T; ++d) {
            noc_async_read_page(w_base + d, pacc, as + d * T16);
        }
        noc_async_read_barrier();
        noc_async_write_multicast(as, mcast_addr(c.rowx0, ry, c.rowx1, ry, as), 2 * HD_T * T16, NCOL - 1, false);
        noc_async_write_barrier();
        *s_ptr(S_GVEC) = fl;
        mcast_flag(c.rowx0, ry, c.rowx1, ry, NCOL - 1, 0, 0, 0, S_SRC_GV, S_GVEC, fl);
    }

    const uint32_t ntot = 4 * np;
    if (np > 0) {
        cb_point(CB_O16, A + L.o16, ntot, T16);
        cb_wait_front(CB_O16, ntot);
    }
    mbar(c, st);
    const uint32_t tag = ++st.rtag;
    asm volatile("fence" ::: "memory");
    *s_ptr(S_RING_GO) = tag;

    const uint32_t base_l1 = A + L.o16;
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t code = (c.qkv_pack >> (6 * s)) & 63u;
        if (code >= 32u && code < 40u) {
            const uint32_t g = code - 32u;
            const uint32_t l1 = base_l1 + (4 * s) * T16;
            // Write K [d0, d2, d1, d3] to DRAM C_K_ALL for Stage 2!
            wrp(C_K_ALL, T16, kv_layer_off + c.y * NKV_T + g * HD_T + 0, l1 + 0 * T16);
            wrp(C_K_ALL, T16, kv_layer_off + c.y * NKV_T + g * HD_T + 2, l1 + 1 * T16);
            wrp(C_K_ALL, T16, kv_layer_off + c.y * NKV_T + g * HD_T + 1, l1 + 2 * T16);
            wrp(C_K_ALL, T16, kv_layer_off + c.y * NKV_T + g * HD_T + 3, l1 + 3 * T16);
            if (!is_l35) {
                const uint32_t gx = cra(C_NOCX0 + g);
                noc_async_write(l1 + 0 * T16, get_noc_addr(gx, ry, A + L1_KV + (0 * PT + c.y) * T16), T16);
                noc_async_write(l1 + 1 * T16, get_noc_addr(gx, ry, A + L1_KV + (2 * PT + c.y) * T16), T16);
                noc_async_write(l1 + 2 * T16, get_noc_addr(gx, ry, A + L1_KV + (1 * PT + c.y) * T16), T16);
                noc_async_write(l1 + 3 * T16, get_noc_addr(gx, ry, A + L1_KV + (3 * PT + c.y) * T16), T16);
                noc_async_writes_flushed();
                *s_ptr(S_SRC_KVA) = tag;
                noc_async_write(s_addr(S_SRC_KVA), get_noc_addr(gx, ry, s_addr(S_KV_ARR_K)), 4);
                noc_async_writes_flushed();
            }
        }
    }
    if (!is_l35) {
        for (uint32_t s = 0; s < np; ++s) {
            const uint32_t code = (c.qkv_pack >> (6 * s)) & 63u;
            if (code < 32u) {
                const uint32_t g = code >> 2;
                const uint32_t hh = code & 3u;
                const uint32_t gx = cra(C_NOCX0 + g);
                const uint32_t l1 = base_l1 + (4 * s) * T16;
                noc_async_write(l1 + 0 * T16, get_noc_addr(gx, ry, A + L1_Q + (hh * HD_T + 0) * T16), T16);
                noc_async_write(l1 + 1 * T16, get_noc_addr(gx, ry, A + L1_Q + (hh * HD_T + 2) * T16), T16);
                noc_async_write(l1 + 2 * T16, get_noc_addr(gx, ry, A + L1_Q + (hh * HD_T + 1) * T16), T16);
                noc_async_write(l1 + 3 * T16, get_noc_addr(gx, ry, A + L1_Q + (hh * HD_T + 3) * T16), T16);
            }
        }
        if (c.x < H_KV) {
            wait_ge(S_KV_ARR_K, tag);
            wait_ge(S_KV_ARR_V, tag);
            const uint32_t dst_y = c.nocy[(c.y == 0) ? (PT - 1u) : (c.y - 1u)];
            const uint32_t tbase = tag << 4;
            for (uint32_t r = 0; r < VRING_NEG; ++r) {
                if (r > 0) {
                    wait_ge(S_RN0 + r, tbase + r);
                }
                const uint32_t seg = (c.y + r) % PT;
                for (uint32_t d = 0; d < HD_T; ++d) {
                    const uint32_t koff = A + L1_KV + (d * PT + seg) * T16;
                    noc_async_write(koff, get_noc_addr(c.colx, dst_y, koff), T16);
                }
                const uint32_t voff = A + L1_KV + (PT * HD_T + seg * HD_T) * T16;
                noc_async_write(voff, get_noc_addr(c.colx, dst_y, voff), HD_T * T16);
                noc_async_writes_flushed();
                *s_ptr(S_SRC_RN) = tbase + r + 1;
                noc_async_write(s_addr(S_SRC_RN), get_noc_addr(c.colx, dst_y, s_addr(S_RN0 + r + 1)), 4);
                noc_async_writes_flushed();
            }
            wait_ge(S_RN0 + VRING_NEG, tbase + VRING_NEG);
        }
    }

    noc_async_writes_flushed();
    if (np > 0) {
        cb_pop_front(CB_O16, ntot);
    }
}

C3_OS void gu_write(const Op& o, const Core& c, uint32_t A, BState& st) {
    const uint32_t np = mm_pairs(o, c.x);
    const uint32_t p0 = mm_pair0(o, c.x);
    const uint32_t ntot = 4 * np;
    if (np > 0) {
        cb_point(CB_O8, A + L1_HG + 4 * p0 * T8, ntot, T8);
        cb_wait_front(CB_O8, ntot);
    }
    mbar(c, st);
    ring_neg_x(2, c, A + L1_HG, st);
    if (np > 0) {
        cb_pop_front(CB_O8, ntot);
    }
}

C3_OS void attn_write(const Core& c, uint32_t A, BState& st) {
    if (c.x < H_KV) {
        cb_point(CB_O16, A + L1_IN0_D + (c.x * GQA * HD_T) * T16, GQA * HD_T, T16);
        cb_wait_front(CB_O16, GQA * HD_T);
    }
    ring_neg_x(3, c, A + L1_IN0_D, st);
    if (c.x < H_KV) {
        cb_pop_front(CB_O16, GQA * HD_T);
    }
}

C3_OS void boot(const Core& c) {
    for (uint32_t w = 0; w < S_WORDS; ++w) {
        *s_ptr(w) = 0;
    }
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

C3_HOT void op_end(const Core& c, uint32_t op) {
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    wait_ge(S_NCDONE, op + 1);
    inc_w(c.hubx, c.huby, S_ARR);
    if (c.is_hub()) {
        wait_ge(S_ARR, NCORES * (op + 1));
        *s_ptr(S_GO) = op + 1;
        mcast_flag(c.gx0, c.gy0, c.gx1, c.gy1, NCORES - 1, 0, 0, 0, S_SRC_GO, S_GO, op + 1);
    }
    wait_ge(S_GO, op + 1);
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
    for (uint32_t op = 0; op < N_OPS; ++op) {
        Op o;
        Lay L;
        take_oplay(o, L, op);
        switch (o.kind) {
            case K_MM:
                if (c.y < PT) {
                    if (o.what == W_QKV) {
                        qkv_write(o, c, L, A, op, st);
                    } else if (o.what == W_GU) {
                        gu_write(o, c, A, st);
                    } else if (o.what == W_O || o.what == W_DOWN) {
                        fused_rms_brisc(c, L, A, st, true);
                    }
                } else if (c.y == WF_Y) {
                    feed_w_mcast(o, c, L, A, op, st);
                } else {
                    // Idle rows PT..8 still participate in mbar!
                    mbar(c, st);
                }
                break;
            case K_ATTN:
                if (c.y < PT) {
                    attn_write(c, A, st);
                }
                break;
            case K_EMBED:
                if (c.y < PT) {
                    fused_rms_brisc(c, L, A, st, false);
                }
                break;
            default: break;
        }
        op_end(c, op);
    }
    noc_async_full_barrier();
}
