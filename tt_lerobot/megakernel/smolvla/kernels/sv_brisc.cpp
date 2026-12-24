// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (SMOL_VISION) BRISC (NoC 1):
//   - Boot barrier + per-op hub global barrier
//   - Distributed mode-R in0 sources (supports bf16 & bfp8 H_S; W_CONN now MM_R on 44 cores!)
//   - Output writers for MM (sub-block aware, bfp8 H_S), 2-round NORM2, and 2-cam Attention
#include "api/dataflow/dataflow_api.h"
#include "api/debug/waypoint.h"
#include "sv_defs.hpp"

using namespace smol;
using namespace sv;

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
    uint32_t x, y, lin, wfx, wfy, ifx, ify, hubx, huby, colx, rowy, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

SMOL_OS void load_core(Core& c) {
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX);
    c.wfy = rta(R_WFY);
    c.ifx = rta(R_IFX);
    c.ify = rta(R_IFY);
    c.hubx = rta(R_HUBX);
    c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX);
    c.rowy = rta(R_ROWY);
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
        case W_PATCH: return C_IM2COL;
        case W_SQKV:
        case W_SFC1: return C_XN_S8;
        case W_SO: return C_CTX_S;
        case W_SFC2: return C_H_S;
        default: return C_SHUF_S;  // W_CONN
    }
}

SMOL_OS void in0_source(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, uint32_t cam0) {
    const uint32_t rp = o.rpb, kt = o.kt, k_per = o.piece / mm_in0_sub(o);
    const uint32_t q = c.x, r0 = c.y * rp;
    const uint32_t tb = o.in0_8 ? T8 : T16;
    const auto src = bdram(in0_arg(o), tb);
    const uint32_t cam_page_off = (o.what == W_PATCH) ? cam0 * S_M * S_D : 0;
    const uint32_t dst = A + L.in0, y = c.nocy[c.y];
    const uint32_t k0 = q * k_per;
    for (uint32_t r = 0; r < rp; ++r) {
        for (uint32_t kk = 0; kk < k_per; ++kk) {
            noc_async_read_page(cam_page_off + (r0 + r) * kt + k0 + kk, src, dst + (r * kt + k0 + kk) * tb);
        }
    }
    noc_async_read_barrier();
    if (q >= 1) {
        wait_ge(S_IV0 + q - 1, (k << 16) + 1);
    }
    for (uint32_t r = 0; r < rp; ++r) {
        const uint32_t a = dst + (r * kt + k0) * tb;
        noc_async_write_multicast(a, mcast_addr(c.rowx0, y, c.rowx1, y, a), k_per * tb, NCOL - 1, false);
    }
    noc_async_write_barrier();
    *s_ptr(S_IV0 + q) = (k << 16) + 1;
    mcast_flag(c.rowx0, y, c.rowx1, y, NCOL - 1, 0, 0, 0, S_SRC_I, S_IV0 + q, (k << 16) + 1);
}

SMOL_OS void mm_write(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t cam0) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, ct = o.ct, p0 = mm_pair0(o, c.x), r0 = c.y * rp;
    const uint32_t nsub = mm_nsub(ct, rp), nr = rp / nsub, n = ct * nr;
    const bool is8 = (o.out_8 != 0);
    const uint32_t ocb = is8 ? CB_O8 : CB_O32;
    const uint32_t tb = is8 ? T8 : T32;
    cb_point(ocb, A + (is8 ? L.o16 : L.o32), 2 * n, tb);
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        for (uint32_t sub = 0; sub < nsub; ++sub) {
            const uint32_t r0_sub = r0 + sub * nr;
            cb_wait_front(ocb, n);
            const uint32_t l1 = get_read_ptr(ocb);
            for (uint32_t r = 0; r < nr; ++r) {
                const uint32_t row = r0_sub + r;
                for (uint32_t t = 0; t < ct; ++t) {
                    const uint32_t col = ct * p + t;
                    const uint32_t src = l1 + (r * ct + t) * tb;
                    switch (o.what) {
                        case W_PATCH:
                        case W_SO:
                        case W_SFC2: wrp(C_X_S, T32, row * S_D + col, src); break;
                        case W_SQKV: wrp(C_QKV_S, T8, row * S_NQKV + col, src); break;
                        case W_SFC1: wrp(C_H_S, T8, row * S_I + col, src); break;
                        case W_CONN: wrp(C_X_V, T32, (cam0 * S_SHUF_M + row) * V_D + col, src); break;
                        default: break;
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(ocb, n);
        }
    }
}

SMOL_OS void norm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const bool is8 = (o.out_8 != 0);
    const uint32_t ocb = is8 ? CB_O8 : CB_O16;
    const uint32_t tb = is8 ? T8 : T16;
    const uint32_t dst_arg = is8 ? C_XN_S8 : C_XN_S;
    cb_point(ocb, A + L.o16, 8, tb);
    cb_point(CB_O32, A + L.o32, 2, T32);
    for (uint32_t it = c.lin; it < o.items; it += NNORM) {
        const bool hi = (it >= NNORM);
        const uint32_t r = it / NCG_S, grp = it % NCG_S, c0 = grp * 8;
        cb_wait_front(CB_O32, 2);
        const uint32_t src = get_read_ptr(CB_O32);
        const uint32_t row0 = it - grp;
        const uint32_t dst = A + L.r + ((hi ? NCG_S : 0u) + grp) * 2 * T32;
        for (uint32_t g = 0; g < NCG_S; ++g) {
            const uint32_t pl = (row0 + g) % NNORM;
            noc_async_write(src, get_noc_addr(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], dst), 2 * T32);
        }
        noc_async_write_barrier();
        for (uint32_t g = 0; g < NCG_S; ++g) {
            const uint32_t pl = (row0 + g) % NNORM;
            inc_w(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], hi ? S_NR1 : S_NR0);
        }
        cb_pop_front(CB_O32, 2);
        for (uint32_t t0 = 0; t0 < 8; t0 += 4) {
            cb_wait_front(ocb, 4);
            const uint32_t l1 = get_read_ptr(ocb);
            for (uint32_t t = 0; t < 4; ++t) {
                wrp(dst_arg, tb, r * S_D + c0 + t0 + t, l1 + t * tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(ocb, 4);
        }
    }
}

SMOL_OS void attn_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    uint32_t h = 0, g = 0;
    if (!s_attn_map(c.x, c.y, h, g)) {
        return;
    }
    cb_point(CB_O8, A + L.o16, 4 * S_HD, T8);
    for (uint32_t bc = 0; bc < BAT_CAMS; ++bc) {
        const uint32_t r0 = bc * S_M + g * 4;
        cb_wait_front(CB_O8, 4 * S_HD);
        const uint32_t l1 = get_read_ptr(CB_O8);
        for (uint32_t rr = 0; rr < 4; ++rr) {
            for (uint32_t d = 0; d < S_HD; ++d) {
                wrp(C_CTX_S, T8, (r0 + rr) * S_D + h * S_HD + d, l1 + (rr * S_HD + d) * T8);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, 4 * S_HD);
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
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + 512 * 1024);
    if (c.is_hub()) {
        prof[0] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
#endif
    uint32_t k = 0;
    for (uint32_t grp = 0; grp < N_GROUPS; ++grp) {
        const uint32_t cam0 = grp * BAT_CAMS;
        for (uint32_t op = 0; op < N_OPS_CAM; ++op, ++k) {
            Op o;
            Lay L;
            take_oplay(o, L, k);
            switch (o.kind) {
                case K_MM:
                    if (c.y < o.nb) {
                        if (c.x < mm_in0_srcs(o)) {
                            in0_source(o, c, L, A, k, cam0);
                        }
                        mm_write(o, c, L, A, cam0);
                    }
                    break;
                case K_NORM:
                    if (c.lin < NNORM && c.lin < o.items) {
                        norm_write(o, c, L, A);
                    }
                    break;
                case K_ATTN:
                    attn_write(o, c, L, A);
                    break;
                default: break;
            }
            op_end(c, k);
#ifdef SMOL_PROFILE
            if (c.is_hub() && k < 255) {
                prof[k + 1] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
            }
#endif
        }
    }
#ifdef SMOL_PROFILE
    if (c.is_hub()) {
        asm volatile("fence" ::: "memory");
        wrp(C_X_S, T32, 0, A + 512 * 1024);
        noc_async_write_barrier();
    } else if (c.x == 0 && c.y == 0) {
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        wrp(C_X_S, T32, 1, A + 1160 * 1024);
        noc_async_write_barrier();
    }
#endif
    noc_async_full_barrier();
}
