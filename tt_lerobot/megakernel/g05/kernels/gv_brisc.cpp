// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (G05_VISION) BRISC (NoC 1):
//   - Boot barrier + per-op hub barrier
//   - Distributed mode-R in0 sources (bfp8 for block & merger FC2!)
//   - Output writers (batched 4-tile norm_write, bfp8 block activations!)
#include "api/dataflow/dataflow_api.h"
#include "gv_defs.hpp"

using namespace g05;
using namespace gv;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
G05_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

G05_OS void load_core(Core& c) {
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
        case W_PATCH: return C_PATCHES;
        case W_VQKV:
        case W_VFC1: return C_XN8_S;
        case W_VO: return C_CTX_S;
        case W_VFC2: return C_H_S;
        case W_MFC1: return C_SHUF_S;
        default: return C_MH_S;  // W_MFC2
    }
}

G05_OS void in0_source(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, q = c.x, r0 = c.y * rp;
    const uint32_t it = mm_itile(o);
    const auto src = bdram(in0_arg(o), it);
    const uint32_t dst = A + L.in0, y = c.nocy[c.y];
    for (uint32_t r = 0; r < rp; ++r) {
        for (uint32_t kk = 0; kk < pc; ++kk) {
            noc_async_read_page((r0 + r) * kt + q * pc + kk, src, dst + (r * kt + q * pc + kk) * it);
        }
    }
    noc_async_read_barrier();
    if (q >= 1) {
        wait_ge(S_IV0 + q - 1, (k << 16) + 1);
    }
    for (uint32_t r = 0; r < rp; ++r) {
        const uint32_t a = dst + (r * kt + q * pc) * it;
        noc_async_write_multicast(a, mcast_addr(c.rowx0, y, c.rowx1, y, a), pc * it, NCOL - 1, false);
    }
    noc_async_write_barrier();
    *s_ptr(S_IV0 + q) = (k << 16) + 1;
    mcast_flag(c.rowx0, y, c.rowx1, y, NCOL - 1, 0, 0, 0, S_SRC_I, S_IV0 + q, (k << 16) + 1);
}

// Pure NoC 1 column multicaster on y == WF_Y (0 contention with NCRISC NoC 0 DRAM reads!)
G05_OS void feed_w_mcast(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, uint32_t* wbase) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq, pb = mm_page_bytes(o), nr = o.nb;
    if (pages == 0) {
        return;
    }
    const uint32_t s0 = A + L.stage, dst = A + L.w;
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[nr - 1];
    const uint32_t base_tag = k << 16;
    for (uint32_t j = 0; j < pages; ++j) {
        wait_ge(S_WF_PROD, base_tag + j + 1);
        wait_credits(S_W_RDY0, nr, wbase, j + 1);
        mcast_flag(
            c.colx, y0, c.colx, y1, nr, s0 + (j & 7u) * pb, dst + (j % L.w_slots) * pb, pb, S_SRC_W, S_W_VAL,
            base_tag + j + 1);
        asm volatile("fence" ::: "memory");
        *s_ptr(S_WF_CONS) = base_tag + j + 1;
    }
    for (uint32_t r = 0; r < nr; ++r) {
        wbase[r] += pages;
    }
}

G05_OS void mm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, p0 = mm_pair0(o, c.x), r0 = c.y * rp;
    const bool out8 = (o.out_8 != 0);
    const bool out32 = (o.what == W_MFC2);
    const uint32_t ocb = out8 ? CB_O8 : (out32 ? CB_O32 : CB_O16);
    const uint32_t tb = out8 ? T8 : (out32 ? T32 : T16);
    cb_point(ocb, A + (out8 ? L.o8 : (out32 ? L.o32 : L.o16)), 4 * rp, tb);
    const uint32_t n = 2 * rp;
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        cb_wait_front(ocb, n);
        const uint32_t l1 = get_read_ptr(ocb);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = i >> 1, t = i & 1u;
            const uint32_t row = r0 + r, src = l1 + i * tb;
            switch (o.what) {
                case W_PATCH:
                case W_VO:
                case W_VFC2: wrp(C_X_S, T16, row * V_D + 2 * p + t, src); break;
                case W_VFC1: wrp(C_H_S, T8, row * V_I + 2 * p + t, src); break;
                case W_MFC1: wrp(C_MH_S, T8, row * V_I + 2 * p + t, src); break;
                case W_MFC2: wrp(C_VIS_OUT, T32, row * V_OUT_D + 2 * p + t, src); break;
                case W_VQKV: {
                    const uint32_t cam = row / V_CAM_MT;
                    const uint32_t rc = row % V_CAM_MT;
                    const uint32_t kind = p / V_HEADS;  // 0=Q, 1=K, 2=V
                    const uint32_t h = p % V_HEADS;
                    const uint32_t dst_arg = (kind == 0) ? C_Q_S : (kind == 1) ? C_K_S : C_V_S;
                    wrp(dst_arg, T8, ((cam * V_HEADS + h) * V_CAM_MT + rc) * V_HD + t, src);
                    break;
                }
                default: break;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(ocb, n);
    }
}

// Batched 4-tile norm_write (fixes 1-tile flush overhead across 49 LayerNorms!)
G05_OS void norm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const bool out8 = (o.out_8 != 0);
    const uint32_t ocb = out8 ? CB_O8 : CB_O16;
    const uint32_t tb = out8 ? T8 : T16;
    const uint32_t dst_arg = out8 ? C_XN8_S : C_XN_S;
    cb_point(ocb, A + (out8 ? L.o8 : L.o16), 8, tb);
    cb_point(CB_O32, A + L.o32, 2, T32);
    const uint32_t r = c.lin / NCG_V, grp = c.lin % NCG_V, c0 = grp * 8;
    cb_wait_front(CB_O32, 2);
    const uint32_t src = get_read_ptr(CB_O32);
    const uint32_t row0 = c.lin - grp;
    const uint32_t dst = A + L.r + 2 * grp * T32;
    for (uint32_t g = 0; g < NCG_V; ++g) {
        const uint32_t pl = row0 + g;
        noc_async_write(src, get_noc_addr(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], dst), 2 * T32);
    }
    noc_async_write_barrier();
    for (uint32_t g = 0; g < NCG_V; ++g) {
        const uint32_t pl = row0 + g;
        inc_w(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], S_NR);
    }
    cb_pop_front(CB_O32, 2);
    for (uint32_t t0 = 0; t0 < 8; t0 += 4) {
        cb_wait_front(ocb, 4);
        const uint32_t l1 = get_read_ptr(ocb);
        for (uint32_t t = 0; t < 4; ++t) {
            wrp(dst_arg, tb, r * V_D + c0 + t0 + t, l1 + t * tb);
        }
        noc_async_writes_flushed();
        cb_pop_front(ocb, 4);
    }
}

G05_OS void attn_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O8, A + L.o8, 2 * V_HD, T8);
    const uint32_t ch = c.lin / V_ATT_G, part = c.lin % V_ATT_G;
    const uint32_t cam = ch / V_HEADS, h = ch % V_HEADS;
    uint32_t r0 = 0, nr = 0;
    v_attn_slice(part, r0, nr);
    for (uint32_t rr = 0; rr < nr; ++rr) {
        cb_wait_front(CB_O8, V_HD);
        const uint32_t l1 = get_read_ptr(CB_O8);
        const uint32_t row = cam * V_CAM_MT + r0 + rr;
        for (uint32_t d = 0; d < V_HD; ++d) {
            wrp(C_CTX_S, T8, row * V_D + h * V_HD + d, l1 + d * T8);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, V_HD);
    }
}

G05_OS void boot(const Core& c) {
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

G05_OS void op_end(const Core& c, uint32_t k) {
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
#ifdef G05_PROF_GV
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + 851968);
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
                if (c.lin < o.items) {
                    attn_write(o, c, L, A);
                }
                break;
            default: break;
        }
        op_end(c, op);
#ifdef G05_PROF_GV
        if (c.is_hub()) {
            prof[op + 1] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        }
#endif
    }
#ifdef G05_PROF_GV
    if (c.is_hub()) {
        asm volatile("fence" ::: "memory");
        wrp(C_VIS_OUT, T32, 0, A + 851968);
        noc_async_write_barrier();
    }
#endif
    noc_async_full_barrier();
}
