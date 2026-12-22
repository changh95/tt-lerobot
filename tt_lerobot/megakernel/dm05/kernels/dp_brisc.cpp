// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (DM05_PREFIX) BRISC (NoC 1):
//   - Boot barrier + per-op hub barrier
//   - Distributed mode-R in0 sources + mode-S band feeder (W_VDOWN)
//   - Output writers for Embed, RMSNorm (PRE & POST_RES), QKV, QK-Norm+RoPE, Attn, O, GU, Down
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

DM_OS void load_core(Core& c) {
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
        case W_VQKV:
        case W_VGU: return C_XN_V;
        case W_VO: return C_CTX_V;
        default: return C_H_V;  // W_VDOWN
    }
}

DM_OS void in0_source(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, q = c.x, r0 = c.y * rp;
    const auto src = bdram(in0_arg(o), T16);
    const uint32_t dst = A + L.in0, y = c.nocy[c.y];
    for (uint32_t r = 0; r < rp; ++r) {
        const uint32_t row = (r0 + r < MT) ? (r0 + r) : (MT - 1);
        for (uint32_t kk = 0; kk < pc; ++kk) {
            noc_async_read_page(row * kt + q * pc + kk, src, dst + (r * kt + q * pc + kk) * T16);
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

DM_OS void feed_in0_s(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, BState& st) {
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

DM_OS void mm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, p0 = mm_pair0(o, c.x), r0 = c.y * rp;
    const bool is16 = (o.what == W_VQKV || o.what == W_VGU);
    const uint32_t ocb = is16 ? CB_O16 : CB_O32;
    const uint32_t tb = is16 ? T16 : T32;
    cb_point(ocb, A + (is16 ? L.o16 : L.o32), 4 * rp, tb);
    const uint32_t n = (o.epi == E_GEGLU) ? rp : (2 * rp);
    const uint32_t kv_layer_off = o.layer * MAX_PT * V_NKV;
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        cb_wait_front(ocb, n);
        const uint32_t l1 = get_read_ptr(ocb);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = (o.epi == E_GEGLU) ? i : (i >> 1);
            const uint32_t t = (o.epi == E_GEGLU) ? 0 : (i & 1u);
            const uint32_t row = r0 + r, src = l1 + i * tb;
            switch (o.what) {
                case W_VO:
                case W_VDOWN: wrp(C_TEMP_V, T32, row * V_D + 2 * p + t, src); break;
                case W_VGU: wrp(C_H_V, T16, row * V_I + p, src); break;
                case W_VQKV: {
                    const uint32_t col = 2 * p + t;
                    if (col < V_NQ) {
                        const uint32_t h = col / V_HD;
                        const uint32_t d = col % V_HD;
                        wrp(C_Q_V, T16, (h * MT + row) * V_HD + d, src);
                    } else if (row < PT) {
                        if (col < V_NQ + V_NKV) {
                            wrp(C_K_ALL, T16, kv_layer_off + row * V_NKV + (col - V_NQ), src);
                        } else {
                            wrp(C_V_ALL, T16, kv_layer_off + row * V_NKV + (col - V_NQ - V_NKV), src);
                        }
                    }
                    break;
                }
                default: break;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(ocb, n);
    }
}

DM_OS void norm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const bool is_post = (o.what == W_VPOST_ATTN || o.what == W_VPOST_MLP);
    const uint32_t r = c.lin / NCG_V, grp = c.lin % NCG_V, c0 = grp * V_NORM_K;
    cb_point(CB_STAT, A + L.d, 1, T32);
    if (is_post) {
        cb_point(CB_O32, A + L.o32, 8, T32);
    } else {
        cb_point(CB_O16, A + L.o16, V_NORM_K, T16);
    }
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
    } else {
        for (uint32_t t0 = 0; t0 < V_NORM_K; t0 += 4) {
            cb_wait_front(CB_O16, 4);
            const uint32_t l1 = get_read_ptr(CB_O16);
            for (uint32_t t = 0; t < 4; ++t) {
                wrp(C_XN_V, T16, r * V_D + c0 + t0 + t, l1 + t * T16);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_O16, 4);
        }
    }
}

DM_OS void qk_rope_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O16, A + L.o16, 4, T16);
    const uint32_t k_layer_off = o.layer * MAX_PT * V_NKV;
    for (uint32_t it = c.lin; it < o.items; it += NCORES) {
        const uint32_t r = it / 12;
        const uint32_t hs = it % 12;
        const bool is_q = (hs < V_HQ);
        const uint32_t kh = hs - V_HQ;
        for (uint32_t d = 0; d < 4; ++d) {
            cb_wait_front(CB_O16, 2);
            const uint32_t l1 = get_read_ptr(CB_O16);
            if (is_q) {
                wrp(C_Q_V, T16, (hs * MT + r) * V_HD + d, l1);
                wrp(C_Q_V, T16, (hs * MT + r) * V_HD + d + 4, l1 + T16);
            } else {
                wrp(C_K_ALL, T16, k_layer_off + r * V_NKV + kh * V_HD + d, l1);
                wrp(C_K_ALL, T16, k_layer_off + r * V_NKV + kh * V_HD + d + 4, l1 + T16);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_O16, 2);
        }
    }
}

DM_OS void attn_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O16, A + L.o16, 2 * V_HD, T16);
    const uint32_t r = c.lin / V_HKV, g = c.lin % V_HKV;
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
    BState st;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        Op o;
        Lay L;
        take_oplay(o, L, op);
        switch (o.kind) {
            case K_MM:
                if (c.y < o.nb) {
                    if (o.mode == MM_R && c.x < mm_nq(o)) {
                        in0_source(o, c, L, A, op);
                    }
                    mm_write(o, c, L, A);
                } else if (o.mode == MM_S && c.y == IF_Y && c.x < o.nb) {
                    feed_in0_s(o, c, L, A, op, st);
                }
                break;
            case K_NORM:
                if (c.lin < o.items) {
                    norm_write(o, c, L, A);
                }
                break;
            case K_QK_ROPE:
                if (c.lin < o.items) {
                    qk_rope_write(o, c, L, A);
                }
                break;
            case K_ATTN:
                if (c.lin < o.items) {
                    attn_write(o, c, L, A);
                }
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
