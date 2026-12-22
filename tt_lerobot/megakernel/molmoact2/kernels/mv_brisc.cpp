// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (MOLMO_VISION) BRISC (NoC 1):
//   - Boot barrier + per-op hub global barrier
//   - Distributed mode-R in0 sources + mode-S band feeder (W_SFC2, W_PROJ_W2)
//   - Output writers for MM (with dual write to X_L18 on layer 18!), Norm, SigLIP Attn, Pool Repack Q_IN, Pool Attn
#include "api/dataflow/dataflow_api.h"
#include "mv_defs.hpp"

using namespace molmo;
using namespace mv;

namespace {

constexpr uint32_t NUM_CAMS = get_compile_time_arg_val(CT_NUM_CAMS);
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

MO_OS void load_core(Core& c) {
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
        case W_SFC1: return C_XN_S;
        case W_SO: return C_CTX_S;
        case W_SFC2: return C_H_S;
        case W_PQ: return C_Q_IN;
        case W_PKV: return C_X_POOL;
        case W_PO: return C_P_CTX;
        case W_PROJ_GU: return C_P_OUT;
        default: return C_P_H;  // W_PROJ_W2
    }
}

MO_OS void in0_source(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, uint32_t cam) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, q = c.x, r0 = c.y * rp;
    const auto src = bdram(in0_arg(o), T16);
    const uint32_t cam_page_off = (o.what == W_PATCH) ? cam * S_M * S_KP : 0;
    const uint32_t dst = A + L.in0, y = c.nocy[c.y];
    for (uint32_t r = 0; r < rp; ++r) {
        for (uint32_t kk = 0; kk < pc; ++kk) {
            noc_async_read_page(cam_page_off + (r0 + r) * kt + q * pc + kk, src, dst + (r * kt + q * pc + kk) * T16);
        }
    }
    noc_async_read_barrier();
    if (q >= 1) {
        wait_ge(S_IV0 + q - 1, (k << 16) + 1);
    }
    for (uint32_t r = 0; r < rp; ++r) {
        const uint32_t a = dst + (r * kt + q * pc) * T16;
        noc_async_write_multicast(a, mcast_addr(c.rowx0, y, c.rowx1, y, a), pc * T16, NCOL - 1, false);
    }
    noc_async_write_barrier();
    *s_ptr(S_IV0 + q) = (k << 16) + 1;
    mcast_flag(c.rowx0, y, c.rowx1, y, NCOL - 1, 0, 0, 0, S_SRC_I, S_IV0 + q, (k << 16) + 1);
}

struct BState {
    uint32_t ibase[NCOL] = {};
};

MO_OS void feed_in0_s(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, BState& st) {
    const uint32_t rp = o.rpb, r0 = c.x * rp, kt = o.kt, pc = o.piece, nq = kt / pc;
    const uint32_t pb = rp * pc * T16;
    const uint32_t s0 = A + L.stage, dst = A + L.in0;
    const uint32_t x0 = c.rowx0, x1 = c.rowx1, y = c.rowy;
    const auto src = bdram(in0_arg(o), T16);
    auto read_pg = [&](uint32_t j) {
        const uint32_t buf = s0 + (j & 1) * pb;
        for (uint32_t r = 0; r < rp; ++r) {
            for (uint32_t kk = 0; kk < pc; ++kk) {
                noc_async_read_page((r0 + r) * kt + j * pc + kk, src, buf + (r * pc + kk) * T16);
            }
        }
    };
    read_pg(0);
    noc_async_read_barrier();
    for (uint32_t j = 0; j < nq; ++j) {
        wait_credits(S_I_RDY0, NCOL, st.ibase, j + 1);
        mcast_flag(
            x0, y, x1, y, NCOL, s0 + (j & 1) * pb, dst + (j % IN0_SLOTS) * pb, pb, S_SRC_I, S_I_VAL,
            (k << 16) + j + 1);
        if (j + 1 < nq) {
            read_pg(j + 1);
            noc_async_read_barrier();
        }
    }
    for (uint32_t r = 0; r < NCOL; ++r) {
        st.ibase[r] += nq;
    }
}

MO_OS void mm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t rp = o.rpb, np = mm_pairs(o, c.x), p0 = mm_pair0(o, c.x), r0 = c.y * rp;
    if (np == 0) {
        return;
    }
    const bool is16 = mm_out_is16(o.what);
    const uint32_t ocb = is16 ? CB_O16 : CB_O32;
    const uint32_t tb = is16 ? T16 : T32;
    cb_point(ocb, A + (is16 ? L.o16 : L.o32), 4 * rp, tb);
    const uint32_t n = (o.epi == E_SWIGLU) ? rp : (2 * rp);
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        cb_wait_front(ocb, n);
        const uint32_t l1 = get_read_ptr(ocb);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = (o.epi == E_SWIGLU) ? i : (i >> 1);
            const uint32_t t = (o.epi == E_SWIGLU) ? 0 : (i & 1u);
            const uint32_t row = r0 + r, col = 2 * p + t, src = l1 + i * tb;
            switch (o.what) {
                case W_PATCH:
                case W_SO:
                    wrp(C_X_S, T32, row * S_D + col, src);
                    break;
                case W_SFC2:
                    wrp(C_X_S, T32, row * S_D + col, src);
                    if (o.layer == S_L_EARLY) {
                        wrp(C_X_L18, T32, row * S_D + col, src);
                    }
                    break;
                case W_SQKV: wrp(C_QKV_S, T16, row * S_NQKV + col, src); break;
                case W_SFC1: wrp(C_H_S, T16, row * S_I + col, src); break;
                case W_PQ: wrp(C_P_Q, T16, row * S_DCTX + col, src); break;
                case W_PKV: wrp(C_P_KV, T16, row * (2 * S_DCTX) + col, src); break;
                case W_PO: wrp(C_P_OUT, T16, row * S_D + col, src); break;
                case W_PROJ_GU: wrp(C_P_H, T16, row * P_PROJ_I + p, src); break;
                case W_PROJ_W2: wrp(C_IMG_TILE, T16, row * V_D + col, src); break;
                default: break;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(ocb, n);
    }
}

MO_OS void norm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O16, A + L.o16, S_NORM_K, T16);
    cb_point(CB_O32, A + L.o32, 2, T32);
    const uint32_t r = c.lin / NCG_S, grp = c.lin % NCG_S, c0 = grp * S_NORM_K;
    cb_wait_front(CB_O32, 2);
    const uint32_t src = get_read_ptr(CB_O32);
    const uint32_t row0 = c.lin - grp;
    const uint32_t dst = A + L.r + grp * 2 * T32;
    for (uint32_t g = 0; g < NCG_S; ++g) {
        const uint32_t pl = row0 + g;
        noc_async_write(src, get_noc_addr(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], dst), 2 * T32);
    }
    noc_async_write_barrier();
    for (uint32_t g = 0; g < NCG_S; ++g) {
        const uint32_t pl = row0 + g;
        inc_w(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], S_NR);
    }
    cb_pop_front(CB_O32, 2);
    for (uint32_t t0 = 0; t0 < S_NORM_K; t0 += 4) {
        cb_wait_front(CB_O16, 4);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t t = 0; t < 4; ++t) {
            wrp(C_XN_S, T16, r * S_D + c0 + t0 + t, l1 + t * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, 4);
    }
}

MO_OS void attn_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    uint32_t h = 0, g = 0;
    if (!s_attn_map(c.x, c.y, h, g)) {
        return;
    }
    cb_point(CB_O16, A + L.o16, 2 * S_HD, T16);
    const uint32_t r0 = g * S_ATT_QR;
    for (uint32_t rr = 0; rr < S_ATT_QR; ++rr) {
        cb_wait_front(CB_O16, S_HD);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t d = 0; d < S_HD; ++d) {
            wrp(C_CTX_S, T16, (r0 + rr) * S_DCTX + h * S_HD + d, l1 + d * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, S_HD);
    }
}

MO_OS void pool_repack_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O16, A + L.o16, P_M, T16);
    const uint32_t ct = c.lin;
    cb_wait_front(CB_O16, P_M);
    const uint32_t l1 = get_read_ptr(CB_O16);
    for (uint32_t r = 0; r < P_M; ++r) {
        wrp(C_Q_IN, T16, r * P_IN_D + ct, l1 + r * T16);
    }
    noc_async_writes_flushed();
    cb_pop_front(CB_O16, P_M);
}

MO_OS void pattn_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O16, A + L.o16, S_HD, T16);
    for (uint32_t it = c.lin; it < o.items; it += NCORES) {
        const uint32_t r = it / S_HEADS;
        const uint32_t h = it % S_HEADS;
        cb_wait_front(CB_O16, S_HD);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t d = 0; d < S_HD; ++d) {
            wrp(C_P_CTX, T16, r * S_DCTX + h * S_HD + d, l1 + d * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, S_HD);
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
    BState st;
    uint32_t k = 0;
    for (uint32_t cam = 0; cam < NUM_CAMS; ++cam) {
        for (uint32_t op = 0; op < N_OPS_CAM; ++op, ++k) {
            Op o;
            Lay L;
            take_oplay(o, L, k);
            switch (o.kind) {
                case K_MM:
                    if (c.y < o.nb) {
                        if (o.mode == MM_R && c.x < mm_nq(o)) {
                            in0_source(o, c, L, A, k, cam);
                        }
                        mm_write(o, c, L, A);
                    } else if (o.mode == MM_S && c.y == IF_Y && c.x < o.nb) {
                        feed_in0_s(o, c, L, A, k, st);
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
                case K_POOL_REPACK:
                    if (c.lin < o.items) {
                        pool_repack_write(o, c, L, A);
                    }
                    break;
                case K_PATTN:
                    if (c.lin < o.items) {
                        pattn_write(o, c, L, A);
                    }
                    break;
                default: break;
            }
            op_end(c, k);
        }
    }
    noc_async_full_barrier();
}
