// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (NAT_PREFIX) BRISC (NoC 1):
//   - Boot barrier + broadcast ctrl_buf (valid_len) + per-op hub barrier
//   - Distributed mode-R in0 sources
//   - Output writers for MM, RMSNorm (+ exact OUT_HIDDEN row L-1 extract on W_FINAL_RMS!),
//     ShortConv (+ exact CONV_STATE rows L-2 & L-1 extract!), QKNorm, and FullAttention!
#include "api/dataflow/dataflow_api.h"
#include "np_defs.hpp"

using namespace nat;
using namespace np;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
NAT_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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

// Extract single row `src_row` (0..31) from a bf16 tile at `src_tile` into row 0 of a zeroed bf16 tile at `dst_tile`
NAT_OS void extract_row_to_row0(uint32_t dst_tile, uint32_t src_tile, uint32_t src_row, bool zero_only) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    for (uint32_t i = 0; i < T16 / 4; ++i) {
        d[i] = 0;
    }
    if (!zero_only) {
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_tile);
        const uint32_t sb = (src_row >> 4) * 256u + (src_row & 15u) * 8u;
        for (uint32_t w = 0; w < 8; ++w) {
            d[w] = s[sb + w];
            d[128 + w] = s[sb + 128 + w];
        }
    }
    asm volatile("fence" ::: "memory");
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, hubx, huby, colx, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

NAT_OS void load_core(Core& c) {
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
        case W_CONV_IN:
        case W_FQKV:
        case W_VGU: return C_XN_V;
        case W_VO: return C_CTX_V;
        default: return C_H_V;  // W_VDOWN
    }
}

NAT_OS void in0_source(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t rp = o.rpb, kt = o.kt, pc = o.piece, q = c.x, r0 = c.y * rp;
    const auto src = bdram(in0_arg(o), T16);
    const uint32_t dst = A + L.in0, y = c.nocy[c.y];
    for (uint32_t r = 0; r < rp; ++r) {
        for (uint32_t kk = 0; kk < pc; ++kk) {
            noc_async_read_page((r0 + r) * kt + q * pc + kk, src, dst + (r * kt + q * pc + kk) * T16);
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

NAT_OS void mm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t rp = o.rpb, p0 = mm_pair0(o, c.x), r0 = c.y * rp;
    const uint32_t n = (o.epi == E_SWIGLU) ? rp : (2 * rp);
    cb_point(CB_O16, A + L.o16, 4 * rp, T16);
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        cb_wait_front(CB_O16, n);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = (o.epi == E_SWIGLU) ? i : (i >> 1);
            const uint32_t t = (o.epi == E_SWIGLU) ? 0u : (i & 1u);
            const uint32_t row = r0 + r, src = l1 + i * T16;
            const uint32_t col = 2 * p + t;
            switch (o.what) {
                case W_VO:
                case W_VDOWN: wrp(C_X_V, T16, row * P_D + col, src); break;
                case W_VGU: wrp(C_H_V, T16, row * P_I + p, src); break;
                case W_CONV_IN: {
                    const uint32_t blk = col / P_D;
                    const uint32_t c_in = col % P_D;
                    const uint32_t dst_arg = (blk == 0) ? C_BCX_B : (blk == 1 ? C_BCX_C : C_BCX_X);
                    wrp(dst_arg, T16, row * P_D + c_in, src);
                    break;
                }
                case W_FQKV: {
                    const uint32_t aidx = full_idx(o.layer);
                    if (col < P_NQ) {
                        wrp(C_Q_RAW, T16, row * P_NQ + col, src);
                    } else if (col < P_NQ + P_NKV) {
                        wrp(C_K_RAW, T16, row * P_NKV + (col - P_NQ), src);
                    } else {
                        wrp(C_VC0 + aidx, T16, row * P_NKV + (col - P_NQ - P_NKV), src);
                    }
                    break;
                }
                default: break;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, n);
    }
}

NAT_OS void rms_write(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t valid_len) {
    if (c.lin >= o.items) {
        return;
    }
    const bool is_final = (o.what == W_FINAL_RMS);
    const uint32_t dst_arg = is_final ? C_PREFIX_OUT : C_XN_V;
    const uint32_t r = c.lin / NCG_P, grp = c.lin % NCG_P, c0 = grp * 8;
    const uint32_t t_last = (valid_len > 0u) ? ((valid_len - 1u) >> 5) : 0u;
    const uint32_t row_last = (valid_len > 0u) ? ((valid_len - 1u) & 31u) : 0u;

    cb_point(CB_O32, A + L.o32, 1, T32);
    cb_point(CB_O16, A + L.o16, 8, T16);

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
        inc_w(cra(C_NOCX0 + pl % NCOL), c.nocy[pl / NCOL], S_NR0);
    }
    cb_pop_front(CB_O32, 1);

    for (uint32_t t0 = 0; t0 < 8; t0 += 4) {
        cb_wait_front(CB_O16, 4);
        invalidate_l1_cache();
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t t = 0; t < 4; ++t) {
            wrp(dst_arg, T16, r * P_D + c0 + t0 + t, l1 + t * T16);
        }
        if (is_final && r == t_last) {
            const uint32_t tmp = A + L.stage;
            for (uint32_t t = 0; t < 4; ++t) {
                extract_row_to_row0(tmp, l1 + t * T16, row_last, false);
                wrp(C_OUT_HIDDEN, T16, c0 + t0 + t, tmp);
                noc_async_writes_flushed();
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, 4);
    }
}

NAT_OS void sconv_write(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t pt, uint32_t valid_len) {
    if (c.lin >= P_D) {
        return;
    }
    const uint32_t d = c.lin;
    const uint32_t cidx = conv_idx(o.layer);
    cb_point(CB_O16, A + L.o16, 4, T16);
    for (uint32_t t = 0; t < pt; ++t) {
        cb_wait_front(CB_O16, 1);
        wrp(C_CTX_V, T16, t * P_D + d, get_read_ptr(CB_O16));
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, 1);
    }
    // Receive 2 bx tiles (bx_prev, bx_last) one-by-one from TRISC (wrap-safe for any PT!)
    const uint32_t s0_tile = A + L.stage;
    const uint32_t s1_tile = A + L.stage + T16;
    const uint32_t r1 = (valid_len > 0u) ? (valid_len - 1u) : 0u;
    const uint32_t t1 = r1 >> 5, row1 = r1 & 31u;
    const uint32_t r0 = (valid_len >= 2u) ? (valid_len - 2u) : 0u;
    const uint32_t t0 = r0 >> 5, row0 = r0 & 31u;

    cb_wait_front(CB_O16, 1);
    invalidate_l1_cache();
    if (valid_len >= 2u && t0 != t1) {
        extract_row_to_row0(s0_tile, get_read_ptr(CB_O16), row0, false);
    } else if (valid_len < 2u) {
        extract_row_to_row0(s0_tile, get_read_ptr(CB_O16), 0, true);
    }
    cb_pop_front(CB_O16, 1);

    cb_wait_front(CB_O16, 1);
    invalidate_l1_cache();
    const uint32_t bx_last = get_read_ptr(CB_O16);
    extract_row_to_row0(s1_tile, bx_last, row1, valid_len == 0u);
    if (valid_len >= 2u && t0 == t1) {
        extract_row_to_row0(s0_tile, bx_last, row0, false);
    }
    wrp(C_CONV_STATE, T16, cidx * 64 + d * 2 + 0, s0_tile);
    wrp(C_CONV_STATE, T16, cidx * 64 + d * 2 + 1, s1_tile);
    noc_async_writes_flushed();
    cb_pop_front(CB_O16, 1);
}

NAT_OS void qknorm_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    if (c.lin >= o.items) {
        return;
    }
    const uint32_t aidx = full_idx(o.layer);
    cb_point(CB_O16, A + L.o16, 2 * P_HD, T16);
    for (uint32_t it = c.lin; it < o.items; it += NCORES) {
        const uint32_t r = it / (P_HQ + P_HKV);
        const uint32_t hi = it % (P_HQ + P_HKV);
        const bool is_k = (hi >= P_HQ);
        const uint32_t h = is_k ? (hi - P_HQ) : hi;
        const uint32_t dst_arg = is_k ? (C_KC0 + aidx) : C_Q_V;
        const uint32_t n_tiles = is_k ? P_NKV : P_NQ;
        cb_wait_front(CB_O16, P_HD);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t d = 0; d < P_HD; ++d) {
            wrp(dst_arg, T16, r * n_tiles + h * P_HD + d, l1 + d * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, P_HD);
    }
}

NAT_OS void fattn_write(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t pt) {
    if (c.x >= 8 || c.y >= P_HKV) {
        return;
    }
    const uint32_t kh = c.y, g = c.x;
    cb_point(CB_O16, A + L.o16, 2 * P_HD, T16);
    for (uint32_t qi = g; qi < 2 * pt; qi += 8) {
        const uint32_t qh = 2 * kh + (qi / pt);
        const uint32_t qt = qi % pt;
        cb_wait_front(CB_O16, P_HD);
        const uint32_t l1 = get_read_ptr(CB_O16);
        for (uint32_t d = 0; d < P_HD; ++d) {
            wrp(C_CTX_V, T16, qt * P_NQ + qh * P_HD + d, l1 + d * T16);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, P_HD);
    }
}

NAT_OS void boot(const Core& c) {
    for (uint32_t w = 0; w < S_WORDS; ++w) {
        *s_ptr(w) = 0;
    }
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(c.hubx, c.huby, sem_arr), 1);
    if (c.is_hub()) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        noc_async_read_page(0, bdram(C_CTRL, 64), s_addr(S_CTRL));
        noc_async_read_barrier();
        invalidate_l1_cache();
        noc_async_write_multicast(
            s_addr(S_CTRL), mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, s_addr(S_CTRL)), 64, NCORES - 1, false);
        noc_async_write_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(sem_go, mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, sem_go), NCORES - 1);
        noc_async_writes_flushed();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
}

NAT_OS void global_barrier(const Core& c, uint32_t k, uint32_t& hub_arr) {
    noc_async_full_barrier();
    wait_ge(S_NCDONE, k + 1);
    inc_w(c.hubx, c.huby, S_ARR);
    if (c.is_hub()) {
        hub_arr += NCORES;
        wait_ge(S_ARR, hub_arr);
        *s_ptr(S_GO) = k + 1;
        mcast_flag(c.gx0, c.gy0, c.gx1, c.gy1, NCORES - 1, 0, 0, 0, S_SRC_GO, S_GO, k + 1);
    }
    wait_ge(S_GO, k + 1);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);

    Core c{};
    load_core(c);
    const uint32_t A = cbase(CB_ARENA);
    boot(c);
    const uint32_t valid_len = s_ptr(S_CTRL)[0];

    uint32_t hub_arr = 0;
    for (uint32_t op = 0; op < N_OPS; ++op) {
        Op o{};
        Lay L{};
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
            case K_RMS: rms_write(o, c, L, A, valid_len); break;
            case K_SCONV: sconv_write(o, c, L, A, PT, valid_len); break;
            case K_QKNORM: qknorm_write(o, c, L, A); break;
            case K_FATTN: fattn_write(o, c, L, A, PT); break;
            default: break;
        }
        global_barrier(c, op, hub_arr);
    }
    noc_async_full_barrier();
}
