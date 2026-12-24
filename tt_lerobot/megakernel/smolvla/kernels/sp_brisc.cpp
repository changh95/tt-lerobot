// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (SMOL_PREFIX) BRISC (NoC 1):
//   - Boot barrier + dense 117-op hub barrier (zero K_NOP barriers!)
//   - Distributed mode-R in0 sources + dual-half in0 source for fused W_CROSS_KV (cols 0..4 K, 5..9 V)
//   - Output writers for Embed, StateProj, RMSNorm, QKV, 2D-mapped Attn, ct=1 O/Down, GU, fused Cross-KV
#include "api/dataflow/dataflow_api.h"
#include "sp_defs.hpp"

using namespace smol;
using namespace sp;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
SMOL_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

SMOL_OS void load_core(Core& c) {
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

FORCE_INLINE uint32_t in0_arg(const Op& o, uint32_t cx) {
    switch (o.what) {
        case W_STATE: return C_STATE;
        case W_VQKV:
        case W_VGU: return C_XN_V;
        case W_VO: return C_CTX_V;
        case W_VDOWN: return C_H_V;
        default: return (cx < 5) ? C_K_TMP : C_V_TMP;  // W_CROSS_KV: cols 0..4=K, 5..9=V!
    }
}

SMOL_OS void in0_source(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, r0 = c.y * rp;
    const bool is_ckv = (o.what == W_CROSS_KV);
    const uint32_t q = is_ckv ? 0u : c.x;
    const uint32_t tb = o.in0_8 ? T8 : T16;
    const auto src = bdram(in0_arg(o, c.x), tb);
    const uint32_t dst = A + L.in0, y = c.nocy[c.y];
    for (uint32_t r = 0; r < rp; ++r) {
        const uint32_t row = (is_ckv && (r0 + r >= PT)) ? (PT - 1) : (r0 + r);
        for (uint32_t kk = 0; kk < pc; ++kk) {
            noc_async_read_page(row * kt + q * pc + kk, src, dst + (r * kt + q * pc + kk) * tb);
        }
    }
    noc_async_read_barrier();
    if (!is_ckv && q >= 1) {
        wait_ge(S_IV0 + q - 1, (k << 16) + 1);
    }
    const uint32_t rx0 = is_ckv ? cra(C_NOCX0 + (c.x < 5 ? 0 : 5)) : c.rowx0;
    const uint32_t rx1 = is_ckv ? cra(C_NOCX0 + (c.x < 5 ? 4 : 9)) : c.rowx1;
    const uint32_t ndst = is_ckv ? 4u : (NCOL - 1);
    for (uint32_t r = 0; r < rp; ++r) {
        const uint32_t a = dst + (r * kt + q * pc) * tb;
        noc_async_write_multicast(a, mcast_addr(rx0, y, rx1, y, a), pc * tb, ndst, false);
    }
    noc_async_write_barrier();
    *s_ptr(S_IV0 + q) = (k << 16) + 1;
    mcast_flag(rx0, y, rx1, y, ndst, 0, 0, 0, S_SRC_I, S_IV0 + q, (k << 16) + 1);
}

SMOL_OS void mm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, ct = o.ct, p0 = mm_pair0(o, c.x), r0 = c.y * rp;
    if (o.what == W_VQKV) {
        cb_point(CB_O16, A + L.o16, 2 * ct * rp, T16);
        if ((o.layer & 1u) == 0) {
            cb_point(CB_O8, A + L.o8, 2 * ct * rp, T8);
        }
    } else if (o.what == W_CROSS_KV || o.what == W_VGU) {
        cb_point(CB_O8, A + L.o8, 2 * ct * rp, T8);
    } else {
        cb_point(CB_O32, A + L.o32, 2 * ct * rp, T32);
    }
    const uint32_t n = (o.epi == E_SWIGLU) ? rp : (ct * rp);
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        const bool out8 =
            (o.what == W_CROSS_KV || o.what == W_VGU) || (o.what == W_VQKV && p >= V_HQ && ((o.layer & 1u) == 0));
        const bool is16 = (o.what == W_VQKV && !out8);
        const uint32_t ocb = out8 ? CB_O8 : (is16 ? CB_O16 : CB_O32);
        const uint32_t tb = out8 ? T8 : (is16 ? T16 : T32);
        cb_wait_front(ocb, n);
        const uint32_t l1 = get_read_ptr(ocb);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = (o.epi == E_SWIGLU || ct == 1) ? i : (i >> 1);
            const uint32_t t = (o.epi == E_SWIGLU || ct == 1) ? 0u : (i & 1u);
            const uint32_t row = r0 + r, src = l1 + i * tb;
            switch (o.what) {
                case W_STATE: wrp(C_X_V, T32, (PT - 1) * V_D + 2 * p + t, src); break;
                case W_VO:
                case W_VDOWN: wrp(C_X_V, T32, row * V_D + p, src); break;
                case W_VGU: wrp(C_H_V, T8, row * V_I + p, src); break;
                case W_VQKV: {
                    if (p < V_HQ) {
                        wrp(C_Q_V, T16, (p * MT + row) * V_HD + t, src);
                    } else if (row < PT) {
                        const uint32_t is_v = (p >= V_HQ + V_HKV) ? 1u : 0u;
                        const uint32_t kh = is_v ? (p - V_HQ - V_HKV) : (p - V_HQ);
                        const uint32_t dst_arg = (o.layer & 1u)
                                                     ? (is_v ? C_V_TMP : C_K_TMP)
                                                     : (is_v ? (C_VC0 + o.layer) : (C_KC0 + o.layer));
                        wrp(dst_arg, tb, row * V_NKV + kh * V_HD + t, src);
                    }
                    break;
                }
                case W_CROSS_KV:
                    if (row < PT) {
                        if (p < 5) {
                            wrp(C_KC0 + o.layer, T8, row * V_NKV + 2 * p + t, src);
                        } else {
                            wrp(C_VC0 + o.layer, T8, row * V_NKV + 2 * (p - 5) + t, src);
                        }
                    }
                    break;
                default: break;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(ocb, n);
    }
}

SMOL_OS void norm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O8, A + L.o8, 10, T8);
    cb_point(CB_O32, A + L.o32, 1, T32);
    const uint32_t r = c.lin / NCG_V, grp = c.lin % NCG_V, c0 = grp * 10;
    cb_wait_front(CB_O32, 1);
    const uint32_t src = get_read_ptr(CB_O32);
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
    cb_pop_front(CB_O32, 1);
    for (uint32_t t0 = 0; t0 < 10; t0 += 5) {
        cb_wait_front(CB_O8, 5);
        const uint32_t l1 = get_read_ptr(CB_O8);
        for (uint32_t t = 0; t < 5; ++t) {
            wrp(C_XN_V, T8, r * V_D + c0 + t0 + t, l1 + t * T8);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, 5);
    }
}

SMOL_OS void attn_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    uint32_t r = 0, g = 0;
    if (!v_attn_map(c.x, c.y, r, g)) {
        return;
    }
    cb_point(CB_O8, A + L.o8, 2 * V_HD, T8);
    for (uint32_t hh = 0; hh < V_GQA; ++hh) {
        const uint32_t h = g * V_GQA + hh;
        cb_wait_front(CB_O8, V_HD);
        const uint32_t l1 = get_read_ptr(CB_O8);
        for (uint32_t d = 0; d < V_HD; ++d) {
            wrp(C_CTX_V, T8, r * V_D + h * V_HD + d, l1 + d * T8);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, V_HD);
    }
}

SMOL_OS void embed_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O32, A + L.o32, 10, T32);
    const uint32_t rt = c.lin / 3, grp = c.lin % 3;
    const uint32_t row = IMG_T + rt;
    for (uint32_t t0 = 0; t0 < 10; t0 += 5) {
        cb_wait_front(CB_O32, 5);
        const uint32_t l1 = get_read_ptr(CB_O32);
        for (uint32_t t = 0; t < 5; ++t) {
            wrp(C_X_V, T32, row * V_D + grp * 10 + t0 + t, l1 + t * T32);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O32, 5);
    }
}

SMOL_OS void boot(const Core& c) {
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

SMOL_OS void op_end(const Core& c, uint32_t k) {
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
#ifdef SMOL_PROFILE
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + 384 * 1024);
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
                    if (o.what == W_CROSS_KV) {
                        if (c.x == 0 || c.x == 5) {
                            in0_source(o, c, L, A, op);
                        }
                    } else if (c.x < mm_nq(o)) {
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
#ifdef SMOL_PROFILE
        if (c.is_hub() && op < 255) {
            prof[op + 1] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        }
#endif
    }
#ifdef SMOL_PROFILE
    if (c.is_hub()) {
        asm volatile("fence" ::: "memory");
        wrp(C_X_V, T32, 0, A + 384 * 1024);
        noc_async_write_barrier();
    }
#endif
    noc_async_full_barrier();
}
