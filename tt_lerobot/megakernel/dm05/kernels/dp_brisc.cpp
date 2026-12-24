// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (DM05_PREFIX) BRISC v2.1 (NoC 1):
//   - Distributed MM_R in0 sources (bf16 XN_V/CTX_V, bfp8 H_V)
//   - Balanced fused W_VQKV writer (cols 0..7: Q_x + 2 V pairs; cols 8..10: K heads)
//   - Fused PostNorm+RMS writer (fp32 X_V + bf16 XN_V), 5x5 Attn writer (bf16 CTX_V), VGU (bfp8 H_V), VDOWN (ct=2 fp32)
#include "api/dataflow/dataflow_api.h"
#include "dp_defs.hpp"

using namespace dm05;
using namespace dp;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
DM_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

DM_OS void load_core(Core& c) {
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
        default: return C_H_V;  // W_VDOWN
    }
}

DM_OS void in0_source(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, q = c.x, r0 = c.y * rp;
    const uint32_t tb = o.in0_8 ? T8 : T16;
    const auto src = bdram(in0_arg(o), tb);
    const uint32_t dst = A + L.in0, y = c.nocy[c.y];
    for (uint32_t r = 0; r < rp; ++r) {
        const uint32_t row = (r0 + r < MT) ? (r0 + r) : (MT - 1);
        for (uint32_t kk = 0; kk < pc; ++kk) {
            noc_async_read_page(row * kt + q * pc + kk, src, dst + (r * kt + q * pc + kk) * tb);
        }
    }
    noc_async_read_barrier();
    if (q >= 1) {
        wait_ge(S_IV0 + q - 1, (k << 16) + 1);
    }
    for (uint32_t r = 0; r < rp; ++r) {
        const uint32_t a = dst + (r * kt + q * pc) * tb;
        noc_async_write_multicast(a, mcast_addr(c.rowx0, y, c.rowx1, y, a), pc * tb, NCOL - 1, false);
    }
    noc_async_write_barrier();
    *s_ptr(S_IV0 + q) = (k << 16) + 1;
    mcast_flag(c.rowx0, y, c.rowx1, y, NCOL - 1, 0, 0, 0, S_SRC_I, S_IV0 + q, (k << 16) + 1);
}

DM_OS void s16_source(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t rp = o.rpb, r0 = c.y * rp, n16 = 16 + 2 * rp * V_HD;
    const uint32_t as = A + L.s16, y = c.nocy[c.y];
    const uint32_t vbase = o.layer * VV_N;
    const bool is_full = layer_is_full(o.layer);
    const auto vacc = bdram(C_VVEC, T16);
    const auto cacc = bdram(is_full ? C_COS_FU : C_COS_SL, T16);
    const auto sacc = bdram(is_full ? C_SIN_FU : C_SIN_SL, T16);
    for (uint32_t d = 0; d < V_HD; ++d) {
        noc_async_read_page(vbase + VV_QNORM + d, vacc, as + d * T16);
        noc_async_read_page(vbase + VV_KNORM + d, vacc, as + (V_HD + d) * T16);
    }
    for (uint32_t r = 0; r < rp; ++r) {
        const uint32_t row = (r0 + r < PT) ? (r0 + r) : (PT - 1);
        for (uint32_t d = 0; d < V_HD; ++d) {
            noc_async_read_page(row * V_HD + d, cacc, as + (16 + r * V_HD + d) * T16);
            noc_async_read_page(row * V_HD + d, sacc, as + (16 + (rp + r) * V_HD + d) * T16);
        }
    }
    noc_async_read_barrier();
    wait_ge(S_IV0 + mm_nq(o) - 1, (k << 16) + 1);
    noc_async_write_multicast(as, mcast_addr(c.rowx0, y, c.rowx1, y, as), n16 * T16, NCOL - 1, false);
    noc_async_write_barrier();
    *s_ptr(S_S16) = (k << 16) + 1;
    mcast_flag(c.rowx0, y, c.rowx1, y, NCOL - 1, 0, 0, 0, S_SRC_S16, S_S16, (k << 16) + 1);
}

DM_OS void mm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, ct = o.ct, p0 = mm_pair0(o, c.x), r0 = c.y * rp;
    const uint32_t kv_layer_off = o.layer * MAX_PT * V_NKV;

    if (o.what == W_VQKV) {
        cb_point(CB_O16, A + L.o16, 4 * rp, T16);
        cb_point(CB_O8, A + L.o8, 16, T8);
        if (c.x < 8) {
            // Q head h = c.x (r*4 batches of 2 bf16 tiles)
            const uint32_t h = c.x;
            for (uint32_t r = 0; r < rp; ++r) {
                const uint32_t row = r0 + r;
                for (uint32_t d = 0; d < 4; ++d) {
                    cb_wait_front(CB_O16, 2);
                    const uint32_t l1 = get_read_ptr(CB_O16);
                    wrp(C_Q_V, T16, (h * MT + row) * V_HD + d, l1);
                    wrp(C_Q_V, T16, (h * MT + row) * V_HD + d + 4, l1 + T16);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O16, 2);
                }
            }
            // Followed by 1 V quad: vh = c.x / 2, vd0 = (c.x & 1) * 4 (4 contiguous tiles)
            const uint32_t vh = c.x >> 1;
            const uint32_t vd0 = (c.x & 1u) * 4u;
            for (uint32_t rb = 0; rb < rp; rb += 2) {
                const uint32_t nr = (rp - rb < 2) ? (rp - rb) : 2u;
                const uint32_t n = 4 * nr;
                cb_wait_front(CB_O8, n);
                const uint32_t l1 = get_read_ptr(CB_O8);
                for (uint32_t r = 0; r < nr; ++r) {
                    const uint32_t row = r0 + rb + r;
                    if (row < PT) {
                        for (uint32_t t = 0; t < 4; ++t) {
                            wrp(C_V_ALL, T8, kv_layer_off + row * V_NKV + vh * V_HD + vd0 + t, l1 + (4 * r + t) * T8);
                        }
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O8, n);
            }
        } else {
            // K heads: c.x==8 -> K0, c.x==9 -> K1, c.x==10 -> K2 (+ K3 on 11x10), c.x==11 -> K3
            const uint32_t nk = np / 2;
            const uint32_t kh0 = c.x - 8;
            for (uint32_t ki = 0; ki < nk; ++ki) {
                const uint32_t kh = kh0 + ki;
                for (uint32_t r = 0; r < rp; ++r) {
                    const uint32_t row = r0 + r;
                    for (uint32_t d = 0; d < 4; ++d) {
                        cb_wait_front(CB_O8, 2);
                        const uint32_t l1 = get_read_ptr(CB_O8);
                        if (row < PT) {
                            wrp(C_K_ALL, T8, kv_layer_off + row * V_NKV + kh * V_HD + d, l1);
                            wrp(C_K_ALL, T8, kv_layer_off + row * V_NKV + kh * V_HD + d + 4, l1 + T8);
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O8, 2);
                    }
                }
            }
        }
        return;
    }

    if (o.what == W_VGU) {
        cb_point(CB_O8, A + L.o8, 12, T8);
        for (uint32_t s = 0; s < np; ++s) {
            const uint32_t q = p0 + s;
            for (uint32_t rb = 0; rb < rp; rb += 2) {
                const uint32_t nr = (rp - rb < 2) ? (rp - rb) : 2u;
                const uint32_t n = 2 * nr;
                cb_wait_front(CB_O8, n);
                const uint32_t l1 = get_read_ptr(CB_O8);
                for (uint32_t r = 0; r < nr; ++r) {
                    const uint32_t row = r0 + rb + r;
                    wrp(C_H_V, T8, row * V_I + 2 * q + 0, l1 + (2 * r + 0) * T8);
                    wrp(C_H_V, T8, row * V_I + 2 * q + 1, l1 + (2 * r + 1) * T8);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O8, n);
            }
        }
        return;
    }

    cb_point(CB_O16, A + L.o16, 2 * ct * rp, T16);
    const uint32_t n = ct * rp;
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        cb_wait_front(CB_O16, n);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = i >> 1;
            const uint32_t t = i & 1u;
            const uint32_t row = r0 + r, src = l1 + i * T16;
            wrp(C_TEMP_V, T16, row * V_D + ct * p + t, src);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, n);
    }
}

DM_OS void norm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const bool is_post = (o.what == W_VPOST_ATTN_RMS2 || o.what == W_VPOST_MLP_RMS1);
    const uint32_t r = c.lin / NCG_V, grp = c.lin % NCG_V, c0 = grp * V_NORM_K;
    const uint32_t row0 = c.lin - grp;
    cb_point(CB_STAT, A + L.stat, 1, T32);
    cb_point(CB_O16, A + L.o16, V_NORM_K, T16);
    if (is_post) {
        cb_point(CB_O32, A + L.o32, 8, T32);
    }

    auto xchg_stat = [&](uint32_t slot_off, uint32_t sync_w) {
        cb_wait_front(CB_STAT, 1);
        const uint32_t src = get_read_ptr(CB_STAT);
        const uint32_t dst = A + L.r + (slot_off + grp) * T32;
        for (uint32_t g = 0; g < NCG_V; ++g) {
            const uint32_t pl = row0 + g;
            noc_async_write(src, get_noc_addr(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], dst), T32);
        }
        noc_async_write_barrier();
        for (uint32_t g = 0; g < NCG_V; ++g) {
            const uint32_t pl = row0 + g;
            inc_w(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], sync_w);
        }
        cb_pop_front(CB_STAT, 1);
    };

    xchg_stat(0, S_NR0);

    if (is_post) {
        for (uint32_t t0 = 0; t0 < V_NORM_K; t0 += 4) {
            cb_wait_front(CB_O32, 4);
            const uint32_t l1 = get_read_ptr(CB_O32);
            for (uint32_t t = 0; t < 4; ++t) {
                wrp(C_X_V, T32, r * V_D + c0 + t0 + t, l1 + t * T32);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_O32, 4);
        }
        xchg_stat(NCG_V, S_NR1);
    }

    for (uint32_t t0 = 0; t0 < V_NORM_K; t0 += 5) {
        cb_wait_front(CB_O16, 5);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t t = 0; t < 5; ++t) {
            wrp(C_XN_V, T16, r * V_D + c0 + t0 + t, l1 + t * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, 5);
    }
}

DM_OS void attn_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    uint32_t r = 0, g = 0;
    if (!v_attn_map(c.x, c.y, r, g)) {
        return;
    }
    cb_point(CB_O16, A + L.o16, 2 * V_HD, T16);
    for (uint32_t hh = 0; hh < V_GQA; ++hh) {
        const uint32_t h = g * V_GQA + hh;
        cb_wait_front(CB_O16, V_HD);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t d = 0; d < V_HD; ++d) {
            wrp(C_CTX_V, T16, r * V_NQ + h * V_HD + d, l1 + d * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, V_HD);
    }
}

DM_OS void embed_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O32, A + L.o32, 8, T32);
    const uint32_t rt = c.lin / 4, grp = c.lin % 4;
    for (uint32_t t0 = 0; t0 < 20; t0 += 4) {
        cb_wait_front(CB_O32, 4);
        const uint32_t l1 = get_read_ptr(CB_O32);
        for (uint32_t t = 0; t < 4; ++t) {
            wrp(C_X_V, T32, rt * V_D + grp * 20 + t0 + t, l1 + t * T32);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O32, 4);
    }
}

DM_OS void boot(const Core& c) {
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

DM_OS void op_end(const Core& c, uint32_t k) {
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
#ifdef DP_PROF
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + 900 * 1024);
    if (c.is_hub()) {
        prof[0] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
#endif
    for (uint32_t op = 0; op < N_OPS; ++op) {
        Op o;
        Lay L;
        take_oplay(o, L, op);
        switch (o.kind) {
            case K_MM:
                if (c.y < o.nb) {
                    if (c.x < mm_nq(o)) {
                        in0_source(o, c, L, A, op);
                    } else if (o.what == W_VQKV && c.x == 8) {
                        s16_source(o, c, L, A, op);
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
#ifdef DP_PROF
        if (c.is_hub() && op < 255) {
            prof[op + 1] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        }
#endif
    }
#ifdef DP_PROF
    if (c.is_hub()) {
        asm volatile("fence" ::: "memory");
        wrp(C_X_V, T32, 0, A + 900 * 1024);
        noc_async_write_barrier();
    }
#endif
    noc_async_full_barrier();
}
