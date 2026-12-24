// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (MOLMO_PREFIX) BRISC (NoC 1): ct=2 High-BW writers + 11-col multi-piece bfp8 in0_source!
#include "api/dataflow/dataflow_api.h"
#include "mp_defs.hpp"

using namespace molmo;
using namespace mp;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
MO_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

MO_OS void load_core(Core& c) {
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

FORCE_INLINE void take_oplay(Op& o, Lay& L, uint32_t k) {
    wait_ge(S_OPK, k + 1);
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

FORCE_INLINE uint32_t in0_arg(const Op& o) {
    switch (o.what) {
        case W_VQKV:
        case W_VGU: return C_XN_V;
        case W_VO: return C_CTX_V;
        default: return C_H_V;
    }
}

// Multi-piece distributed bfp8 in0_source (all 11 cols participate for W_VDOWN nq=16!)
MO_OS void in0_source(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, nq = kt / pc, r0 = c.y * rp;
    const auto src = bdram(in0_arg(o), T8);
    const uint32_t dst = A + L.in0, y = c.nocy[c.y];
    for (uint32_t q = c.x; q < nq; q += NCOL) {
        for (uint32_t r = 0; r < rp; ++r) {
            const uint32_t row = (r0 + r < MT) ? (r0 + r) : (MT - 1);
            for (uint32_t kk = 0; kk < pc; ++kk) {
                noc_async_read_page(row * kt + q * pc + kk, src, dst + (r * kt + q * pc + kk) * T8);
            }
        }
    }
    noc_async_read_barrier();
    for (uint32_t q = c.x; q < nq; q += NCOL) {
        if (q >= 1) {
            wait_ge(S_IV0 + q - 1, (k << 16) + 1);
        }
        for (uint32_t r = 0; r < rp; ++r) {
            const uint32_t a = dst + (r * kt + q * pc) * T8;
            noc_async_write_multicast(a, mcast_addr(c.rowx0, y, c.rowx1, y, a), pc * T8, NCOL - 1, false);
        }
        noc_async_write_barrier();
        *s_ptr(S_IV0 + q) = (k << 16) + 1;
        mcast_flag(c.rowx0, y, c.rowx1, y, NCOL - 1, 0, 0, 0, S_SRC_I, S_IV0 + q, (k << 16) + 1);
    }
}

MO_OS void mm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, r0 = c.y * rp;
    const uint32_t kv_layer_off = o.layer * MAX_PT * V_NKV;

    if (o.what == W_VQKV) {
        const uint32_t qk_n = vqkv_qk_n(c.x), qk_0 = vqkv_qk_0(c.x);
        const uint32_t v_n = vqkv_v_n(c.x), v_0 = vqkv_v_0(c.x);
        cb_point(CB_O8, A + L.o8, 8 * rp, T8);

        for (uint32_t hi = 0; hi < qk_n; ++hi) {
            const uint32_t hs = qk_0 + hi;
            const bool is_q = (hs < V_HQ);
            const uint32_t kh = hs - V_HQ;
            for (uint32_t r0_ = 0; r0_ < rp; r0_ += 2) {
                const uint32_t nr = (rp - r0_ < 2) ? 1u : 2u;
                cb_wait_front(CB_O8, 4 * nr);
                const uint32_t l1 = get_read_ptr(CB_O8);
                for (uint32_t rr = 0; rr < nr; ++rr) {
                    const uint32_t row = r0 + r0_ + rr;
                    for (uint32_t d = 0; d < V_HD; ++d) {
                        if (is_q) {
                            wrp(C_Q_V, T8, (hs * MT + row) * V_HD + d, l1 + (rr * V_HD + d) * T8);
                        } else if (row < PT) {
                            wrp(C_K_ALL, T8, kv_layer_off + row * V_NKV + kh * V_HD + d, l1 + (rr * V_HD + d) * T8);
                        }
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O8, 4 * nr);
            }
        }
        for (uint32_t vi = 0; vi < v_n; ++vi) {
            const uint32_t vp = v_0 + vi;
            cb_wait_front(CB_O8, 2 * rp);
            const uint32_t l1 = get_read_ptr(CB_O8);
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t row = r0 + r;
                if (row < PT) {
                    wrp(C_V_ALL, T8, kv_layer_off + row * V_NKV + 2 * vp + 0, l1 + (2 * r + 0) * T8);
                    wrp(C_V_ALL, T8, kv_layer_off + row * V_NKV + 2 * vp + 1, l1 + (2 * r + 1) * T8);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_O8, 2 * rp);
        }
        return;
    }

    const uint32_t p0 = mm_pair0(o, c.x);
    const bool is8 = (o.what == W_VGU);
    const uint32_t ocb = is8 ? CB_O8 : CB_O16;
    const uint32_t tb = is8 ? T8 : T16;
    cb_point(ocb, A + (is8 ? L.o8 : L.o16), 4 * rp, tb);
    const uint32_t n = is8 ? rp : (2 * rp);
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        cb_wait_front(ocb, n);
        const uint32_t l1 = get_read_ptr(ocb);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = is8 ? i : (i >> 1);
            const uint32_t t = is8 ? 0 : (i & 1u);
            const uint32_t row = r0 + r, src = l1 + i * tb;
            if (is8) {
                wrp(C_H_V, T8, row * V_I + p, src);
            } else {
                wrp(C_X_V, T16, row * V_D + 2 * p + t, src);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(ocb, n);
    }
}

MO_OS void norm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t r = c.lin / NCG_V, grp = c.lin % NCG_V, c0 = grp * V_NORM_K;
    cb_point(CB_STAT, A + L.d, 1, T32);
    cb_point(CB_O8, A + L.o8, V_NORM_K, T8);
    cb_wait_front(CB_STAT, 1);
    const uint32_t src = get_read_ptr(CB_STAT);
    const uint32_t row0 = c.lin - grp;
    const uint32_t dst = A + L.r + grp * T32;
    for (uint32_t g = 0; g < NCG_V; ++g) {
        const uint32_t pl = row0 + g;
        noc_async_write(src, get_noc_addr(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], dst), T32);
    }
    noc_async_write_barrier();
    for (uint32_t g = 0; g < NCG_V; ++g) {
        const uint32_t pl = row0 + g;
        inc_w(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], S_NR);
    }
    cb_pop_front(CB_STAT, 1);

    for (uint32_t t0 = 0; t0 < V_NORM_K; t0 += 5) {
        cb_wait_front(CB_O8, 5);
        const uint32_t l1 = get_read_ptr(CB_O8);
        for (uint32_t t = 0; t < 5; ++t) {
            wrp(C_XN_V, T8, r * V_D + c0 + t0 + t, l1 + t * T8);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, 5);
    }
}

MO_OS void attn_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    uint32_t c_idx = 0, g = 0;
    if (!v_attn_map(c.x, c.y, c_idx, g)) {
        return;
    }
    const uint32_t r0 = 2 * c_idx;
    cb_point(CB_O8, A + L.o8, 2 * 2 * V_HD, T8);
    for (uint32_t hh = 0; hh < V_GQA; ++hh) {
        const uint32_t h = g * V_GQA + hh;
        cb_wait_front(CB_O8, 2 * V_HD);
        const uint32_t l1 = get_read_ptr(CB_O8);
        for (uint32_t rr = 0; rr < 2; ++rr) {
            for (uint32_t d = 0; d < V_HD; ++d) {
                wrp(C_CTX_V, T8, (r0 + rr) * V_NQ + h * V_HD + d, l1 + (rr * V_HD + d) * T8);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, 2 * V_HD);
    }
}

MO_OS void embed_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O16, A + L.o16, 8, T16);
    const uint32_t rt = c.lin / 4, grp = c.lin % 4;
    for (uint32_t t0 = 0; t0 < 20; t0 += 4) {
        cb_wait_front(CB_O16, 4);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t t = 0; t < 4; ++t) {
            wrp(C_X_V, T16, rt * V_D + grp * 20 + t0 + t, l1 + t * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, 4);
    }
}

MO_OS void boot(const Core& c) {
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

MO_OS void op_end(const Core& c, uint32_t k) {
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    wait_ge(S_NCDONE, k + 1);
    inc_w(c.hubx, c.huby, S_ARR);
    if (c.is_hub()) {
        wait_ge(S_ARR, NCORES * (k + 1));
        *s_ptr(S_GO) = k + 1;
        mcast_flag(c.gx0, c.gy0, c.gx1, c.gy1, NCORES - 1, 0, 0, 0, S_SRC_GO, S_GO, k + 1);
    }
    wait_ge(S_GO, k + 1);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    boot(c);
    const uint32_t A = cbase(CB_ARENA);
    for (uint32_t op = 0; op < N_OPS; ++op) {
        Op o;
        Lay L;
        take_oplay(o, L, op);
        switch (o.kind) {
            case K_MM:
                if (c.y < o.nb) {
                    if (c.x < mm_nq(o)) {
                        in0_source(o, c, L, A, op);
                    }
                    mm_write(o, c, L, A);
                }
                break;
            case K_NORM:
                if (c.lin < o.items) {
                    norm_write(o, c, L, A);
                }
                break;
            case K_ATTN:
                attn_write(o, c, L, A);
                break;
            case K_EMBED:
                if (c.lin < o.items) {
                    embed_write(o, c, L, A);
                }
                break;
            default: break;
        }
        op_end(c, op);
    }
    noc_async_full_barrier();
}
