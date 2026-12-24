// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (G05_PREFIX) BRISC (NoC 1):
//   - Boot barrier + per-op hub barrier
//   - Distributed mode-R in0 sources (bfp8 for VLM layers!)
//   - Output writers for Proprio MLP, RMSNorm (bfp8), QK-Norm (bfp8 K), FullAttn (bfp8 ctx),
//     96-core GDN Conv (bf16), GDN Scan (bfp8 ctx), fused W_GDN_IN (+AB pair 128), GU (bfp8 H_V), O, Down
#include "api/dataflow/dataflow_api.h"
#include "gp_defs.hpp"

using namespace g05;
using namespace gp;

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
        case W_PROP1: return C_STATE;
        case W_PROP2: return C_PROP_N;
        case W_GDN_IN:
        case W_FQKV:
        case W_FQKV_LAST:
        case W_VGU: return C_XN_V;
        case W_VO: return C_CTX_V;
        default: return C_H_V;  // W_VDOWN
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
    if (o.what == W_VGU) {
        cb_point(CB_O8, A + L.o8, 4 * rp, T8);
    } else if (o.what == W_GDN_IN || o.what == W_FQKV || o.what == W_FQKV_LAST || o.what == W_VO || o.what == W_VDOWN) {
        cb_point(CB_O16, A + L.o16, 4 * rp, T16);
        if (o.what == W_FQKV || o.what == W_FQKV_LAST) {
            cb_point(CB_O8, A + L.o8, 4 * rp, T8);
        }
    } else {
        cb_point(CB_O32, A + L.o32, 4 * rp, T32);
    }
    const uint32_t n = (o.epi == E_SWIGLU) ? rp : (2 * rp);
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        const bool out8 = (o.what == W_VGU) || (o.what == W_FQKV && p >= P_NQ + P_NKV / 2) ||
                          (o.what == W_FQKV_LAST && p >= P_NKV / 2);
        const bool is16 = !out8 && (o.what == W_GDN_IN || o.what == W_FQKV || o.what == W_FQKV_LAST ||
                                    o.what == W_VO || o.what == W_VDOWN);
        const uint32_t ocb = out8 ? CB_O8 : (is16 ? CB_O16 : CB_O32);
        const uint32_t tb = out8 ? T8 : (is16 ? T16 : T32);
        cb_wait_front(ocb, n);
        const uint32_t l1 = get_read_ptr(ocb);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = (o.epi == E_SWIGLU) ? i : (i >> 1);
            const uint32_t t = (o.epi == E_SWIGLU) ? 0 : (i & 1u);
            const uint32_t row = r0 + r, src = l1 + i * tb;
            const uint32_t col = 2 * p + t;
            switch (o.what) {
                case W_PROP1: wrp(C_PROP_H, T32, col, src); break;
                case W_PROP2: wrp(C_PROP_OUT, T32, col, src); break;
                case W_VO:
                case W_VDOWN: wrp(C_X_V, T16, row * P_D + col, src); break;
                case W_VGU: wrp(C_H_V, T8, row * P_I + p, src); break;
                case W_GDN_IN: {
                    if (col < GDN_IN_N) {
                        const uint32_t blk = col / GDN_DT;  // 0=Q, 1=K, 2=V, 3=Z
                        const uint32_t c_in = col % GDN_DT;
                        const uint32_t dst_arg = (blk == 0)   ? C_Q_RAW
                                                 : (blk == 1) ? C_K_RAW
                                                 : (blk == 2) ? C_V_RAW
                                                              : C_Z_V;
                        wrp(dst_arg, T16, row * GDN_DT + c_in, src);
                    } else {
                        // Fused W_GDN_AB pair 128!
                        wrp(C_AB_RAW, T16, row * 2 + (col - GDN_IN_N), src);
                    }
                    break;
                }
                case W_FQKV: {
                    const uint32_t fidx = full_idx(o.layer);
                    if (col < P_NQ) {
                        wrp(C_Q_RAW, T16, row * P_NQ + col, src);
                    } else if (col < 2 * P_NQ) {
                        wrp(C_Z_V, T16, row * P_NQ + (col - P_NQ), src);
                    } else if (col < 2 * P_NQ + P_NKV) {
                        wrp(C_K_RAW, T16, row * P_NKV + (col - 2 * P_NQ), src);
                    } else {
                        wrp(C_VC0 + fidx, T8, row * P_NKV + (col - 2 * P_NQ - P_NKV), src);
                    }
                    break;
                }
                case W_FQKV_LAST: {
                    const uint32_t fidx = full_idx(o.layer);  // 5
                    if (col < P_NKV) {
                        wrp(C_K_RAW, T16, row * P_NKV + col, src);
                    } else {
                        wrp(C_VC0 + fidx, T8, row * P_NKV + (col - P_NKV), src);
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

G05_OS void rms_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O8, A + L.o8, 8, T8);
    cb_point(CB_O32, A + L.o32, 1, T32);
    const uint32_t r = c.lin / NCG_P, grp = c.lin % NCG_P, c0 = grp * 8;
    cb_wait_front(CB_O32, 1);
    const uint32_t src = get_read_ptr(CB_O32);
    const uint32_t row0 = c.lin - grp;
    const uint32_t dst = A + L.r + grp * T32;
    for (uint32_t g = 0; g < NCG_P; ++g) {
        const uint32_t pl = row0 + g;
        noc_async_write(src, get_noc_addr(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], dst), T32);
    }
    noc_async_write_barrier();
    for (uint32_t g = 0; g < NCG_P; ++g) {
        const uint32_t pl = row0 + g;
        inc_w(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], S_NR);
    }
    cb_pop_front(CB_O32, 1);
    for (uint32_t t0 = 0; t0 < 8; t0 += 4) {
        cb_wait_front(CB_O8, 4);
        const uint32_t l1 = get_read_ptr(CB_O8);
        for (uint32_t t = 0; t < 4; ++t) {
            wrp(C_XN_V, T8, r * P_D + c0 + t0 + t, l1 + t * T8);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, 4);
    }
}

G05_OS void ln_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O16, A + L.o16, 8, T16);
    cb_point(CB_O32, A + L.o32, 2, T32);
    const uint32_t grp = c.lin, c0 = grp * 8;
    cb_wait_front(CB_O32, 2);
    const uint32_t src = get_read_ptr(CB_O32);
    const uint32_t dst = A + L.r + 2 * grp * T32;
    for (uint32_t g = 0; g < NCG_P; ++g) {
        noc_async_write(src, get_noc_addr(cra(C_NOCX0 + g % NCOL), c.nocy[g / NCOL], dst), 2 * T32);
    }
    noc_async_write_barrier();
    for (uint32_t g = 0; g < NCG_P; ++g) {
        inc_w(cra(C_NOCX0 + g % NCOL), c.nocy[g / NCOL], S_NR);
    }
    cb_pop_front(CB_O32, 2);
    for (uint32_t t0 = 0; t0 < 8; t0 += 4) {
        cb_wait_front(CB_O16, 4);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t t = 0; t < 4; ++t) {
            wrp(C_PROP_N, T16, c0 + t0 + t, l1 + t * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, 4);
    }
}

G05_OS void qknorm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const bool last_only_k = (o.what == W_FQKNORM_LAST);
    const uint32_t n_heads = last_only_k ? P_HKV : (P_HQ + P_HKV);
    const uint32_t r = c.lin / n_heads;
    const uint32_t h_idx = c.lin % n_heads;
    const bool is_k = last_only_k || (h_idx >= P_HQ);
    const uint32_t h = is_k ? (last_only_k ? h_idx : (h_idx - P_HQ)) : h_idx;
    const uint32_t fidx = full_idx(o.layer);
    const uint32_t dst_arg = is_k ? (C_KC0 + fidx) : C_Q_V;
    const uint32_t dst_stride = is_k ? P_NKV : P_NQ;
    const uint32_t ocb = is_k ? CB_O8 : CB_O16;
    const uint32_t tb = is_k ? T8 : T16;
    cb_point(ocb, A + (is_k ? L.o8 : L.o16), P_HD, tb);

    for (uint32_t d0 = 0; d0 < P_HD; d0 += 4) {
        cb_wait_front(ocb, 4);
        const uint32_t l1 = get_read_ptr(ocb);
        for (uint32_t j = 0; j < 4; ++j) {
            wrp(dst_arg, tb, r * dst_stride + h * P_HD + d0 + j, l1 + j * tb);
        }
        noc_async_writes_flushed();
        cb_pop_front(ocb, 4);
    }
}

G05_OS void fattn_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    uint32_t r = 0, h = 0;
    if (!fattn_map(c.x, c.y, r, h)) {
        return;
    }
    cb_point(CB_O8, A + L.o8, P_HD, T8);
    for (uint32_t d0 = 0; d0 < P_HD; d0 += 4) {
        cb_wait_front(CB_O8, 4);
        const uint32_t l1 = get_read_ptr(CB_O8);
        for (uint32_t j = 0; j < 4; ++j) {
            wrp(C_CTX_V, T8, r * P_D + h * P_HD + d0 + j, l1 + j * T8);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, 4);
    }
}

G05_OS void gdn_conv_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    cb_point(CB_O16, A + L.o16, 2 * GDN_HD, T16);
    const uint32_t half = c.lin / 48;
    const uint32_t hc = c.lin % 48;
    const uint32_t h = hc / 3, comp = hc % 3;
    const uint32_t t_start = (half == 0) ? 0u : (PT / 2);
    const uint32_t t_end = (half == 0) ? (PT / 2) : PT;
    const uint32_t dst_arg = (comp == 0) ? C_GDN_Q : (comp == 1) ? C_GDN_K : C_GDN_V;
    for (uint32_t t = t_start; t < t_end; ++t) {
        cb_wait_front(CB_O16, GDN_HD);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t d = 0; d < GDN_HD; ++d) {
            wrp(dst_arg, T16, t * GDN_DT + h * GDN_HD + d, l1 + d * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, GDN_HD);
    }
}

G05_OS void gdn_scan_write(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, uint32_t& scan_rdy) {
    const uint32_t h = c.lin / GDN_SCAN_W;
    const uint32_t w = c.lin % GDN_SCAN_W;
    cb_point(CB_O8, A + L.o8, 2 * GDN_HD, T8);

    if (w == 0) {
        // Head leader: writes local chunks (i=0, 6) from CB_O8 -> C_CTX_V,
        // and ships remote chunks' out[4] from CB_O32 -> worker w's CB_R for parallel Step 10!
        cb_point(CB_O32, A + L.r, 8, T32);
        for (uint32_t i = 0; i < PT; ++i) {
            if ((i % GDN_SCAN_W) == 0u) {
                cb_wait_front(CB_O8, GDN_HD);
                const uint32_t l1 = get_read_ptr(CB_O8);
                for (uint32_t d = 0; d < GDN_HD; ++d) {
                    wrp(C_CTX_V, T8, i * GDN_DT + h * GDN_HD + d, l1 + d * T8);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O8, GDN_HD);
            } else {
                const uint32_t w_dst = i % GDN_SCAN_W;
                const uint32_t gen = (i / GDN_SCAN_W) + 1;
                const uint32_t dlin = h * GDN_SCAN_W + w_dst;
                const uint32_t dx = cra(C_NOCX0 + dlin % NCOL), dy = c.nocy[dlin / NCOL];
                cb_wait_front(CB_O32, 4);
                noc_async_write(get_read_ptr(CB_O32), get_noc_addr(dx, dy, A + L.r), 4 * T32);
                noc_async_write_barrier();
                *s_ptr(S_SRC_I) = (k << 16) + gen;
                asm volatile("fence" ::: "memory");
                noc_async_write(s_addr(S_SRC_I), get_noc_addr(dx, dy, s_addr(S_IV0 + 5)), 16);
                noc_async_writes_flushed();
                cb_pop_front(CB_O32, 4);
            }
        }
        return;
    }

    // Remote worker w in 1..5:
    //   1. Ship prepared 18-tile fp32 package -> Leader (CB_S32 + CB_X32)
    //   2. Write own Step-10 RMSNormGated output (CB_O8) -> C_CTX_V in parallel!
    cb_point(CB_O32, A + L.o32, 18, T32);
    const uint32_t lead_lin = h * GDN_SCAN_W;
    const uint32_t lx = cra(C_NOCX0 + lead_lin % NCOL), ly = c.nocy[lead_lin / NCOL];
    const uint32_t slot = w - 1;
    const uint32_t dst_s32 = A + L.s32 + slot * 4 * T32;
    const uint32_t dst_x32 = A + L.x32 + slot * 14 * T32;
    uint32_t gen = 0;
    for (uint32_t i = w; i < PT; i += GDN_SCAN_W) {
        ++gen;
        if (gen > 1) {
            ++scan_rdy;
            wait_ge(S_SCAN_RDY, scan_rdy);
        }
        cb_wait_front(CB_O32, 18);
        const uint32_t src = get_read_ptr(CB_O32);
        noc_async_write(src, get_noc_addr(lx, ly, dst_s32), 4 * T32);
        noc_async_write(src + 4 * T32, get_noc_addr(lx, ly, dst_x32), 14 * T32);
        noc_async_write_barrier();
        *s_ptr(S_SRC_I) = (k << 16) + gen;
        asm volatile("fence" ::: "memory");
        noc_async_write(s_addr(S_SRC_I), get_noc_addr(lx, ly, s_addr(S_IV0 + slot)), 16);
        noc_async_writes_flushed();
        cb_pop_front(CB_O32, 18);

        // Write parallel Step-10 output for chunk i -> C_CTX_V!
        cb_wait_front(CB_O8, GDN_HD);
        const uint32_t l1 = get_read_ptr(CB_O8);
        for (uint32_t d = 0; d < GDN_HD; ++d) {
            wrp(C_CTX_V, T8, i * GDN_DT + h * GDN_HD + d, l1 + d * T8);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, GDN_HD);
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
    uint32_t scan_rdy = 0;
#ifdef G05_PROF_GP
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + 720896);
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
            case K_RMS:
                if (c.lin < o.items) {
                    rms_write(o, c, L, A);
                }
                break;
            case K_LN:
                if (c.lin < o.items) {
                    ln_write(o, c, L, A);
                }
                break;
            case K_QKNORM:
                if (c.lin < o.items) {
                    qknorm_write(o, c, L, A);
                }
                break;
            case K_FATTN:
                fattn_write(o, c, L, A);
                break;
            case K_GDN_CONV:
                if (c.lin < o.items) {
                    gdn_conv_write(o, c, L, A);
                }
                break;
            case K_GDN_SCAN:
                if (c.lin < o.items) {
                    gdn_scan_write(o, c, L, A, op, scan_rdy);
                }
                break;
            default: break;
        }
        op_end(c, op);
#ifdef G05_PROF_GP
        if (c.is_hub()) {
            prof[op + 1] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        }
#endif
    }
#ifdef G05_PROF_GP
    if (c.is_hub()) {
        asm volatile("fence" ::: "memory");
        wrp(C_PROP_OUT, T32, 0, A + 720896);
        noc_async_write_barrier();
    }
#endif
    noc_async_full_barrier();
}
