// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (EVO_VISION) BRISC (NoC 1) — Batched Multi-Cam + Unfused W_VFC2 (bfp8 H_S):
//   - Distributed in0 sources for MM_R (4 readers/row!) & MM_S (4-quarter K-streamed bfp8 H_S!)
//   - Output writers for MM (bf16, bfp8 H_S, fp32), zero-exchange LayerNorm, and 2-cam W_VATTN
#include "api/dataflow/dataflow_api.h"
#include "ev_defs.hpp"

using namespace evo;
using namespace ev;

namespace {

constexpr uint32_t NUM_CAMS = NUM_CAMS_CT;
constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
EVO_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

EVO_OS void load_core(Core& c) {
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
        case W_PATCH: return C_IM2COL;
        case W_VQKV:
        case W_VFC1: return C_XN_S;
        case W_VO: return C_CTX_S;
        case W_VFC2: return C_H_S;
        case W_PROJ1: return C_SHUF_N;
        default: return C_P1_S;
    }
}

// Distributed in0 source for BOTH MM_R (bf16, n_kb=1) and MM_S (bfp8 W_VFC2, n_kb=4 quarters!)
EVO_OS void in0_source(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, q = c.x;
    const bool is_proj = (o.what == W_PROJ1 || o.what == W_PROJ2);
    const bool is_s = (o.mode == MM_S);
    const uint32_t tb = in0_is_bfp8(o.what) ? T8 : T16;
    const uint32_t stride = is_s ? V_I : kt;
    const auto src = bdram(in0_arg(o), tb);
    const uint32_t y = c.nocy[c.y];
    const uint32_t q_bytes = rp * kt * tb;
    const uint32_t fl = k << 16;

    for (uint32_t kb = 0; kb < o.n_kb; ++kb) {
        if (is_s && kb >= L.in0_slots) {
            wait_ge(S_I_GO, fl + kb);
        }
        const uint32_t slot = kb % L.in0_slots;
        const uint32_t dst = A + L.in0 + slot * q_bytes;
        const uint32_t k0 = kb * kt + q * pc;
        for (uint32_t r = 0; r < rp; ++r) {
            uint32_t gr;
            if (is_proj) {
                // r = cam (0..NUM_CAMS-1), band y = row within camera (0..7)
                gr = r * V_SHUF_M + c.y;
            } else {
                const uint32_t cam = r / V_RPB;
                const uint32_t rc = r % V_RPB;
                const uint32_t row_c = c.y * V_RPB + rc;
                gr = cam * V_M + ((row_c < V_M) ? row_c : (V_M - 1u));
            }
            for (uint32_t kk = 0; kk < pc; ++kk) {
                noc_async_read_page(gr * stride + k0 + kk, src, dst + (r * kt + q * pc + kk) * tb);
            }
        }
        noc_async_read_barrier();
        if (q >= 1u) {
            wait_ge(S_IV0 + q - 1u, fl + kb + 1u);
        }
        for (uint32_t r = 0; r < rp; ++r) {
            const uint32_t a = dst + (r * kt + q * pc) * tb;
            noc_async_write_multicast(a, mcast_addr(c.rowx0, y, c.rowx1, y, a), pc * tb, NCOL - 1u, true);
            noc_async_writes_flushed();
        }
        *s_ptr(S_IV0 + q) = fl + kb + 1u;
        mcast_flag(c.rowx0, y, c.rowx1, y, NCOL - 1u, 0, 0, 0, S_SRC_I, S_IV0 + q, fl + kb + 1u);
    }
}

EVO_OS void mm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, ct = mm_ct(o.what), sub_r = mm_sub_r(o.what, rp), n_sub = rp / sub_r;
    const uint32_t p0 = mm_pair0(o, c.x);
    const bool is8 = (o.what == W_VFC1 || o.what == W_VQKV);
    const uint32_t ocb = is8 ? CB_O8 : CB_O16;
    const uint32_t tb = is8 ? T8 : T16;
    const uint32_t n = ct * sub_r;
    cb_point(ocb, A + L.o16, 2u * n, tb);

    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            cb_wait_front(ocb, n);
            const uint32_t l1 = get_read_ptr(ocb);
            if (ct == 1u) {
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t cam = i / V_RPB;
                    const uint32_t rc = i % V_RPB;
                    const uint32_t row_c = c.y * V_RPB + rc;
                    if (row_c >= V_M) {
                        continue;
                    }
                    wrp(C_X_S, T16, (cam * V_M + row_c) * V_D + p, l1 + i * T16);
                }
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t rc = i >> 1;
                    const uint32_t col = 2 * p + (i & 1u);
                    const uint32_t src = l1 + i * tb;
                    if (o.what == W_PROJ1) {
                        wrp(C_P1_S, T16, (rc * V_SHUF_M + c.y) * P_D + col, src);
                    } else if (o.what == W_PROJ2) {
                        wrp(C_VIS_OUT, T16, (rc * V_SHUF_M + c.y) * P_D + col, src);
                    } else {
                        const uint32_t row_c = c.y * V_RPB + rc;
                        if (row_c >= V_M) {
                            continue;
                        }
                        const uint32_t gr = sub * V_M + row_c;
                        switch (o.what) {
                            case W_PATCH:
                            case W_VO:
                            case W_VFC2: wrp(C_X_S, T16, gr * V_D + col, src); break;
                            case W_VQKV: wrp(C_QKV_S, T8, gr * V_NQKV + col, src); break;
                            case W_VFC1: wrp(C_H_S, T8, gr * V_I + col, src); break;
                            default: break;
                        }
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(ocb, n);
        }
    }
}

EVO_OS void norm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const bool is_proj = (o.what == W_PROJ_LN);
    const uint32_t ncg = is_proj ? NCG_P : NCG_V;
    const uint32_t stride = is_proj ? V_SHUF_K : V_D;
    const uint32_t w = stride / ncg;
    const uint32_t dst_arg = is_proj ? C_SHUF_N : C_XN_S;
    const uint32_t ocb = is_proj ? CB_O16 : CB_O8;
    const uint32_t otb = is_proj ? T16 : T8;
    cb_point(ocb, A + L.o16, w, otb);
    const uint32_t r = c.lin / ncg, grp = c.lin % ncg, c0 = grp * w;
    if (ncg > 1u) {
        cb_point(CB_O32, A + L.o32, 2, T32);
        cb_wait_front(CB_O32, 2);
        const uint32_t src = get_read_ptr(CB_O32);
        const uint32_t row0 = c.lin - grp;
        const uint32_t dst = A + L.r + grp * 2 * T32;
        for (uint32_t g = 0; g < ncg; ++g) {
            const uint32_t pl = row0 + g;
            noc_async_write(src, get_noc_addr(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], dst), 2 * T32);
        }
        noc_async_write_barrier();
        for (uint32_t g = 0; g < ncg; ++g) {
            const uint32_t pl = row0 + g;
            inc_w(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], S_NR);
        }
        cb_pop_front(CB_O32, 2);
    }
    for (uint32_t t0 = 0; t0 < w; t0 += 7u) {
        const uint32_t n = (w - t0 < 7u) ? (w - t0) : 7u;
        cb_wait_front(ocb, n);
        const uint32_t l1 = get_read_ptr(ocb);
        for (uint32_t t = 0; t < n; ++t) {
            wrp(dst_arg, otb, r * stride + c0 + t0 + t, l1 + t * otb);
        }
        noc_async_writes_flushed();
        cb_pop_front(ocb, n);
    }
}

EVO_OS void attn_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    uint32_t cam = 0, h = 0, g = 0;
    if (!vattn_core_info(c.x, c.y, c.lin, cam, h, g)) {
        return;
    }
    uint32_t r0 = 0, nr = 0;
    vattn_row_range(g, r0, nr);
    const uint32_t cam_row_off = cam * V_M;
    cb_point(CB_O8, A + L.o16, nr * V_HD, T8);
    for (uint32_t rr = 0; rr < nr; ++rr) {
        cb_wait_front(CB_O8, V_HD);
        const uint32_t l1 = get_read_ptr(CB_O8);
        for (uint32_t d = 0; d < V_HD; ++d) {
            wrp(C_CTX_S, T8, (cam_row_off + r0 + rr) * V_D + h * V_HD + d, l1 + d * T8);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, V_HD);
    }
}

EVO_OS void boot(const Core& c) {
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

EVO_OS void op_end(const Core& c, uint32_t k) {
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
            default: break;
        }
        op_end(c, op);
    }
    noc_async_full_barrier();
}
