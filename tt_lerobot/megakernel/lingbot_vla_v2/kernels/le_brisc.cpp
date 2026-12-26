// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (LBV2_EXPERT) BRISC (NoC 1):
//   - Boot + 1-time state_emb + N-step x 36L Zero-Global-Barrier Sparse-MoE AdaRMS Action Expert!
//   - 12 Disjoint 8-Core 1D-Line Groups (g=0..11, lane c=0..7):
//       * Zero HUB bottleneck on CTX (row-hub gather inside g=0..7) and MoE H_e (1D line gather inside g=0..11)
//       * Exact fp32 Router Top-4 on HUB0 (integer-key top-4 on hardware SFPU sigmoid + e_bias, norm * 4.0)
//       * 100% WAR-safe ping-pong B_HE0/B_HE1 & disjoint B_PART_M!
#include "api/dataflow/dataflow_api.h"
#include "le_defs.hpp"

using namespace lbv2;
using namespace le;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t K_TOT = PT + 2;

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
LB_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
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
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}

struct Rect {
    uint32_t x0, y0, x1, y1, n;
};

FORCE_INLINE Rect make_rect(
    const uint32_t* nocx, const uint32_t* nocy, uint32_t cx0, uint32_t cy0, uint32_t cx1, uint32_t cy1, bool self_in) {
    const uint32_t xa = nocx[cx0], xb = nocx[cx1];
    const uint32_t ya = nocy[cy0], yb = nocy[cy1];
    const uint32_t area = (cx1 - cx0 + 1) * (cy1 - cy0 + 1);
    return {
        (xa < xb) ? xa : xb,
        (ya < yb) ? ya : yb,
        (xa < xb) ? xb : xa,
        (ya < yb) ? yb : ya,
        area - (self_in ? 1u : 0u),
    };
}

FORCE_INLINE void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flg_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flg_w)), r.n);
    noc_async_writes_flushed();
}

FORCE_INLINE uint32_t flg_addr(uint32_t off, uint32_t idx = 0) { return cbase(CB_SYNC) + off + (idx << 4); }
FORCE_INLINE void wait_flgs(uint32_t off, uint32_t i0, uint32_t i1, uint32_t v) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + off);
    for (uint32_t i = i0; i < i1; ++i) {
        while (true) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            if (p[i << 2] >= v) break;
        }
    }
}

FORCE_INLINE void unicast_flag(
    uint32_t nx, uint32_t ny, uint32_t src_l1, uint32_t dst_l1, uint32_t bytes, uint32_t f_addr, uint32_t v) {
    *s_ptr(S_SRC_U) = v;
    noc_async_write(src_l1, get_noc_addr(nx, ny, dst_l1), bytes);
    noc_async_write(s_addr(S_SRC_U), get_noc_addr(nx, ny, f_addr), 4);
    noc_async_writes_flushed();
}

FORCE_INLINE void cb_repoint(uint32_t cb, uint32_t addr, uint32_t pages, uint32_t page_bytes) {
    while (cb_free(cb) < get_local_cb_interface(cb).fifo_num_pages) {
    }
    cb_point(cb, addr, pages, page_bytes);
}

FORCE_INLINE void copy_vec64_to_row0(uint32_t src_64, uint32_t dst_tile) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_64);
    uint32_t* d0 = reinterpret_cast<uint32_t*>(dst_tile);
    uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_tile + 512);
    for (uint32_t i = 0; i < 8; ++i) {
        d0[i] = s[i];
        d1[i] = s[8 + i];
    }
    asm volatile("fence" ::: "memory");
}

// IEEE-754 fp32 bits -> sortable signed int32 (exact monotonic order, 2 integer ops!)
FORCE_INLINE int32_t f32_sort_key(uint32_t bits) {
    int32_t s = static_cast<int32_t>(bits);
    return (s < 0) ? (s ^ 0x7FFFFFFF) : s;
}

// Exact 32-bit integer IEEE-754 fp32 in [0, 1] -> Q24 fixed-point (zero soft-float!)
FORCE_INLINE uint32_t f32_01_to_q24(uint32_t bits) {
    if (bits & 0x80000000u) return 0u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp >= 127u) return 1u << 24;
    const uint32_t shift = 126u - exp;
    if (shift >= 24u) return 0u;
    return (0x00800000u | (bits & 0x007FFFFFu)) >> shift;
}

// Convert prod = (q_k / qsum) * 2^31 -> bf16 for value 4.0 * (q_k / qsum) = prod * 2^-29 (RNE, zero soft-float!)
FORCE_INLINE uint16_t prod31_to_bf16_x4(uint32_t prod) {
    if (prod == 0u) return 0u;
    const uint32_t lz = static_cast<uint32_t>(__builtin_clz(prod));
    const uint32_t exp = 129u - lz;
    const uint32_t norm = prod << lz;
    uint32_t bf = (exp << 7) | ((norm >> 24) & 0x7Fu);
    const uint32_t rem = norm & 0xFFFFFFu;
    if (rem > 0x800000u || (rem == 0x800000u && (bf & 1u))) ++bf;
    return static_cast<uint16_t>(bf);
}

// Read element (row in 0..31, col in 0..31) from a tilized fp32 tile at `tile_addr`
FORCE_INLINE uint32_t tile_f32_bits(uint32_t tile_addr, uint32_t row, uint32_t col) {
    const uint32_t face = ((row >> 4) << 1) | (col >> 4);
    const uint32_t idx = (face << 8) | ((row & 15u) << 4) | (col & 15u);
    return reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tile_addr)[idx];
}

// Populate col 0 of a bf16 tile at `tile_addr` from 32 bf16 values `src[0..31]`
FORCE_INLINE void fill_col0_bf16(uint32_t tile_addr, const uint16_t* src) {
    volatile tt_l1_ptr uint16_t* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_addr);
    for (uint32_t r = 0; r < 16; ++r) {
        d[r * 16] = src[r];
        d[512 + r * 16] = src[16 + r];
    }
    asm volatile("fence" ::: "memory");
}

struct BState {
    uint32_t mr = 0;
    uint32_t xn_rdy = 0;
    uint32_t rtr_rdy = 0;
    uint32_t xt_rdy = 0;
    uint32_t kin_xn = 0;
    uint32_t ctx_rdy = 0;
    uint32_t he_rdy = 0;
};

// HUB0 + Group 0 AdaRMSNorm (or Final RMSNorm when `is_final=true`, where scale/shift are omitted!)
LB_OS void do_adanorm_brisc(
    BState& st,
    uint32_t wid,
    uint32_t g,
    uint32_t c,
    uint32_t B,
    uint32_t XN_BASE,
    uint32_t ada_ptr,  // Group 0: 6 x 64B vectors [scale(3), shift(3)]; ignored if is_final
    uint32_t tag,
    bool do_mcast_all,
    bool is_final,
    const Rect& r_g0,
    const Rect& r_horiz,
    const Rect& r_vert,
    const uint8_t* wx,
    const uint8_t* wy) {
    const uint32_t h0x = wx[WID_HUB0], h0y = wy[WID_HUB0];
    if (g == 0) {
        if (!is_final) {
            cb_repoint(CB_S16, B + B_S16, 6, T16);
            cb_reserve_back(CB_S16, 6);
            for (uint32_t i = 0; i < 6; ++i) {
                copy_vec64_to_row0(ada_ptr + i * 64, B + B_S16 + i * T16);
            }
            cb_push_back(CB_S16, 6);
        }

        // Send 2 fp32 sum_sq tiles (r=0, 1) -> HUB0 B_H_STAT[c*2 .. c*2+1]
        cb_point(CB_O32, B + B_O32, 2, T32);
        cb_wait_front(CB_O32, 2);
        unicast_flag(h0x, h0y, get_read_ptr(CB_O32), B + B_H_STAT + c * 2 * T32, 2 * T32, flg_addr(F_STAT_OFF, c), tag);
        cb_pop_front(CB_O32, 2);

        // Wait rstd[0..1] from HUB0
        cb_repoint(CB_MR, B + B_MR, 2, T32);
        cb_reserve_back(CB_MR, 2);
        ++st.mr;
        wait_ge(S_MR, st.mr);
        cb_push_back(CB_MR, 2);

        // Send 6 bf16 normalized tiles [r=0: j=0..2, r=1: j=0..2] -> HUB0 CB_XN!
        cb_point(CB_O16, B + B_O16, 6, T16);
        cb_wait_front(CB_O16, 6);
        const uint32_t l1 = get_read_ptr(CB_O16);
        *s_ptr(S_SRC_U) = tag;
        noc_async_write(l1 + 0 * T16, get_noc_addr(h0x, h0y, XN_BASE + (0 * E_D + c * E_COLS) * T16), E_COLS * T16);
        noc_async_write(l1 + 3 * T16, get_noc_addr(h0x, h0y, XN_BASE + (1 * E_D + c * E_COLS) * T16), E_COLS * T16);
        noc_async_write(s_addr(S_SRC_U), get_noc_addr(h0x, h0y, flg_addr(F_GATH_OFF, c)), 4);
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, 6);
    } else if (wid == WID_HUB0) {
        cb_repoint(CB_STAT, B + B_H_STAT, 16, T32);
        cb_reserve_back(CB_STAT, 16);
        wait_flgs(F_STAT_OFF, 0, 8, tag);
        cb_push_back(CB_STAT, 16);

        cb_point(CB_O32, B + B_O32, 2, T32);
        cb_wait_front(CB_O32, 2);
        ++st.mr;
        mcast_round(r_g0, get_read_ptr(CB_O32), B + B_MR, 2 * T32, S_SRC_MR, S_MR, st.mr);
        cb_pop_front(CB_O32, 2);

        wait_flgs(F_GATH_OFF, 0, 8, tag);
        if (do_mcast_all) {
            ++st.xn_rdy;
            mcast_round(r_horiz, XN_BASE, XN_BASE, RT * E_D * T16, S_SRC_BC, S_XN_RDY, st.xn_rdy);
            mcast_round(r_vert, XN_BASE, XN_BASE, RT * E_D * T16, S_SRC_BC, S_XN_RDY, st.xn_rdy);
        }
        return;
    }

    if (do_mcast_all && wid < 96) {
        ++st.xn_rdy;
        wait_ge(S_XN_RDY, st.xn_rdy);
    }
}

// HUB0 exact fp32 Router Top-4 selection + norm * 4.0 -> packs rtr_pkg & multicasts to ALL 96 workers!
// W_router[l] was already prefetched asynchronously into B + B_H_WRTR while workers ran Attn/O_proj!
LB_NOINL void hub0_router_brisc(
    BState& st,
    uint32_t l,
    uint32_t B,
    uint32_t XN_BASE,
    uint32_t VEC_L1,
    uint64_t ebias_nz_mask,
    const Rect& r_horiz,
    const Rect& r_vert) {
    // Wait prefetched W_router[l] (24 bf16 tiles) -> TRISC computes exact fp32 sigmoid scores[0..1]
    cb_repoint(CB_W16, B + B_H_WRTR, E_D, T16);
    cb_repoint(CB_XN, XN_BASE, RT * E_D, T16);
    cb_reserve_back(CB_W16, E_D);
    cb_reserve_back(CB_XN, RT * E_D);
    noc_async_read_barrier();
    cb_push_back(CB_W16, E_D);
    cb_push_back(CB_XN, RT * E_D);

    // Wait TRISC to produce [scores(r=0), scores(r=1)] (2 fp32 tiles)
    cb_point(CB_O32, B + B_H_RO32, 2, T32);
    cb_wait_front(CB_O32, 2);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t s_base = get_read_ptr(CB_O32);
    const bool has_ebias = ((ebias_nz_mask >> l) & 1ull) != 0;
    const float* eb_l = reinterpret_cast<const float*>(VEC_L1 + l * MOE_E * 4);

    uint32_t active_mask = 0;
    uint8_t top_idx[SUF_LEN][MOE_TOPK];
    uint16_t top_wt[SUF_LEN][MOE_TOPK];

    for (uint32_t t = 0; t < SUF_LEN; ++t) {
        const uint32_t rtile = t >> 5;
        const uint32_t rin = t & 31u;
        const uint32_t row_off = ((rin & 16u) << 7) | ((rin & 15u) << 6);  // face 0/2 byte offset
        const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(s_base + rtile * T32 + row_off);
        const uint32_t* r_hi = r_lo + 256;  // face 1/3 (+1024 B)

        int32_t k0 = -0x7FFFFFFF - 1, k1 = -0x7FFFFFFF - 1, k2 = -0x7FFFFFFF - 1, k3 = -0x7FFFFFFF - 1;
        uint32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;

        auto insert_cand = [&](uint32_t e, uint32_t c_bits) {
            if (has_ebias) {
                union {
                    uint32_t u;
                    float f;
                } cvt;
                cvt.u = c_bits;
                cvt.f += eb_l[e];
                c_bits = cvt.u;
            }
            const int32_t key = f32_sort_key(c_bits);
            if (key > k3) {
                if (key > k1) {
                    if (key > k0) {
                        k3 = k2; e3 = e2; k2 = k1; e2 = e1; k1 = k0; e1 = e0; k0 = key; e0 = e;
                    } else {
                        k3 = k2; e3 = e2; k2 = k1; e2 = e1; k1 = key; e1 = e;
                    }
                } else if (key > k2) {
                    k3 = k2; e3 = e2; k2 = key; e2 = e;
                } else {
                    k3 = key; e3 = e;
                }
            }
        };
        for (uint32_t e = 0; e < 16u; ++e) insert_cand(e, r_lo[e]);
        for (uint32_t e = 0; e < 16u; ++e) insert_cand(16u + e, r_hi[e]);

        const uint32_t best_e[MOE_TOPK] = {e0, e1, e2, e3};

        uint32_t qv[MOE_TOPK];
        uint32_t qsum = 0;
        for (uint32_t k = 0; k < MOE_TOPK; ++k) {
            const uint32_t e = best_e[k];
            const uint32_t bits = (e < 16u) ? r_lo[e] : r_hi[e - 16u];
            qv[k] = f32_01_to_q24(bits);
            qsum += qv[k];
            active_mask |= (1u << e);
            top_idx[t][k] = static_cast<uint8_t>(e);
        }
        if (qsum == 0u) {
            for (uint32_t k = 0; k < MOE_TOPK; ++k) top_wt[t][k] = 0u;
        } else {
            const uint32_t msb = 31u - static_cast<uint32_t>(__builtin_clz(qsum));
            const uint32_t sh = (msb > 15u) ? (msb - 15u) : 0u;
            const uint32_t d = qsum >> sh;
            const uint32_t inv = 0x80000000u / d;
            for (uint32_t k = 0; k < MOE_TOPK; ++k) {
                top_wt[t][k] = prod31_to_bf16_x4((qv[k] >> sh) * inv);
            }
        }
    }
    cb_pop_front(CB_O32, 2);

    // Pack rtr_pkg at B + B_RTR_PKG
    volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_RTR_PKG);
    uint8_t e2slot[MOE_E];
    uint32_t n_active = 0;
    for (uint32_t e = 0; e < MOE_E; ++e) {
        if (active_mask & (1u << e)) {
            hdr[1 + n_active] = e;
            e2slot[e] = static_cast<uint8_t>(n_active);
            ++n_active;
        } else {
            e2slot[e] = 0xFF;
        }
    }
    hdr[0] = n_active;

    // Zero active weight slots [n_active][64] bf16 and fill selected entries
    uint32_t* wt_u32 = reinterpret_cast<uint32_t*>(B + B_RTR_PKG + RTR_HDR_BYTES);
    for (uint32_t i = 0; i < (n_active * 64) / 2; ++i) {
        wt_u32[i] = 0;
    }
    uint16_t* wt_u16 = reinterpret_cast<uint16_t*>(B + B_RTR_PKG + RTR_HDR_BYTES);
    for (uint32_t t = 0; t < SUF_LEN; ++t) {
        for (uint32_t k = 0; k < MOE_TOPK; ++k) {
            const uint32_t slot = e2slot[top_idx[t][k]];
            wt_u16[slot * 64 + t] = top_wt[t][k];
        }
    }
    asm volatile("fence" ::: "memory");

    const uint32_t send_bytes = RTR_HDR_BYTES + ((n_active * 64 * 2 + 63u) & ~63u);
    ++st.rtr_rdy;
    mcast_round(r_horiz, B + B_RTR_PKG, B + B_RTR_PKG, send_bytes, S_SRC_RTR, S_RTR_RDY, st.rtr_rdy);
    mcast_round(r_vert, B + B_RTR_PKG, B + B_RTR_PKG, send_bytes, S_SRC_RTR, S_RTR_RDY, st.rtr_rdy);
}

// Group 0 + HUB0 K_IN (embed_suffix) helper: gather 48 bf16 tiles on HUB0 -> mcast back to Group 0!
LB_OS void kin_gather_mcast(
    BState& st, uint32_t wid, uint32_t g, uint32_t c, uint32_t B, uint32_t XN_BASE, uint32_t tag,
    const Rect& r_g0, const uint8_t* wx, const uint8_t* wy) {
    const uint32_t h0x = wx[WID_HUB0], h0y = wy[WID_HUB0];
    if (g == 0) {
        cb_point(CB_O16, B + B_O16, 6, T16);
        cb_wait_front(CB_O16, 6);
        const uint32_t l1 = get_read_ptr(CB_O16);
        *s_ptr(S_SRC_U) = tag;
        noc_async_write(l1 + 0 * T16, get_noc_addr(h0x, h0y, XN_BASE + (0 * E_D + c * E_COLS) * T16), E_COLS * T16);
        noc_async_write(l1 + 3 * T16, get_noc_addr(h0x, h0y, XN_BASE + (1 * E_D + c * E_COLS) * T16), E_COLS * T16);
        noc_async_write(s_addr(S_SRC_U), get_noc_addr(h0x, h0y, flg_addr(F_GATH_OFF, c)), 4);
        noc_async_writes_flushed();
        cb_pop_front(CB_O16, 6);

        ++st.kin_xn;
        wait_ge(S_KIN_XN, st.kin_xn);
    } else if (wid == WID_HUB0) {
        wait_flgs(F_GATH_OFF, 0, 8, tag);
        ++st.kin_xn;
        mcast_round(r_g0, XN_BASE, XN_BASE, RT * E_D * T16, S_SRC_BC, S_KIN_XN, st.kin_xn);
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t x = rta(R_X);
    const uint32_t y = rta(R_Y);
    const uint32_t wid = rta(R_WID);
    const uint32_t gx0 = rta(R_GX0), gy0 = rta(R_GY0), gx1 = rta(R_GX1), gy1 = rta(R_GY1);
    uint32_t nocx[NCOL], nocy[GRID_Y];
    for (uint32_t i = 0; i < NCOL; ++i) nocx[i] = rta(R_NOCX0 + i);
    for (uint32_t i = 0; i < GRID_Y; ++i) nocy[i] = rta(R_NOCY0 + i);

    const bool is_hub0 = (wid == WID_HUB0);
    const uint32_t g = (wid < 96) ? (wid >> 3) : 0xFF;
    const uint32_t c = (wid < 96) ? (wid & 7u) : 0xFF;
    const bool is_qlead = (g < 8 && ((c & 1u) == 0));
    const bool is_klead = (g == 8);
    const uint32_t hh = c >> 1;  // 0..3 for g < 8

    const uint32_t B = cbase(CB_BIG);
    const uint32_t XN_BASE = cbase(CB_XN);
    const uint32_t VEC_L1 = cbase(CB_VECL1);

    const Rect r_g0    = make_rect(nocx, nocy, 0, 0, 7, 0, false);   // 8 cores: Group 0 (Residual Owners)
    const Rect r_horiz = make_rect(nocx, nocy, 0, 0, 7, 8, false);   // 72 cores: Groups 0..8
    const Rect r_vert  = make_rect(nocx, nocy, 8, 0, 10, 7, false);  // 24 cores: Groups 9..11
    const uint32_t gm = (g < 12) ? g : 0u;
    const Rect r_mygrp = (gm <= 8)
                             ? make_rect(nocx, nocy, 0, gm, 7, gm, true)
                             : make_rect(nocx, nocy, 8 + (gm - 9), 0, 8 + (gm - 9), 7, true);

    // Clear CB_SYNC
    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (SYNC_BYTES >> 2); ++i) sb[i] = 0;
    asm volatile("fence" ::: "memory");

    // Release local NCRISC to read ctrl & start prefetching Layer 0 QKV/O weights!
    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

    // Load boot static tables
    cb_reserve_back(CB_CONST, CST_N_EXP);
    for (uint32_t i = 0; i < CST_N_EXP; ++i) rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    rdp(C_WIDXY, 256, 0, cbase(CB_SYNC) + WIDXY_OFF);

    if (wid < 96) {
        rdp(C_BQKV, BQKV_BYTES, wid, VEC_L1);
    }
    if (g == 0) {
        rdp(C_B0, 16 * 64, c, VEC_L1 + VEC_OFF_B0);
        for (uint32_t i = 0; i < 3; ++i) rdp(C_KIN_MSK, T32, i, B + B_KIN_MSK + i * T32);
    }
    if (is_qlead || is_klead) {
        cb_reserve_back(CB_ROPE, 16);
        const uint32_t ar = get_write_ptr(CB_ROPE);
        for (uint32_t i = 0; i < 8; ++i) {
            rdp(C_COS_E, T16, i, ar + i * T16);
            rdp(C_SIN_E, T16, i, ar + (8 + i) * T16);
        }
    }
    if (is_qlead) {
        cb_reserve_back(CB_MSK, 2 * K_TOT);
        const uint32_t am = get_write_ptr(CB_MSK);
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t t = 0; t < PT; ++t) {
                rdp(C_PMASK, T16, r * PT + t, am + (r * K_TOT + t) * T16);
            }
            for (uint32_t j = 0; j < 2; ++j) {
                rdp(C_SMASK, T16, r * 2 + j, am + (r * K_TOT + PT + j) * T16);
            }
        }
    }
    if (is_hub0) {
        for (uint32_t i = 0; i < RT * E_D; ++i) rdp(C_WOUT, T16, i, B + B_H_WOUT + i * T16);
        for (uint32_t i = 0; i < 2; ++i) rdp(C_BOUT, T16, i, B + B_H_BOUT + i * T16);
        for (uint32_t i = 0; i < 4; ++i) rdp(C_AMASK, T32, i, B + B_H_AMASK + i * T32);
        for (uint32_t i = 0; i < 2; ++i) rdp(C_STATE, T16, i, B + B_H_STATE + i * T16);
        for (uint32_t l = 0; l < E_L; ++l) rdp(C_EBIAS, MOE_E * 4, l, VEC_L1 + l * MOE_E * 4);
        cb_repoint(CB_MR, B + B_MR, 4, T32);
        cb_reserve_back(CB_MR, 4);
        for (uint32_t i = 0; i < 4; ++i) rdp(C_NOISE, T32, i, B + B_MR + i * T32);
    }
    // Zero-init B_S16 (6 tiles) & B_RWT (2 tiles) on all active cores so unused rows/cols stay 0 forever!
    if (wid <= WID_HUB0) {
        volatile tt_l1_ptr uint32_t* s16z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_S16);
        for (uint32_t i = 0; i < (6 * T16) >> 2; ++i) s16z[i] = 0;
        volatile tt_l1_ptr uint32_t* rwtz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + B_RWT);
        for (uint32_t i = 0; i < (2 * T16) >> 2; ++i) rwtz[i] = 0;
    }

    noc_async_read_barrier();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    cb_push_back(CB_CONST, CST_N_EXP);
    if (is_qlead || is_klead) cb_push_back(CB_ROPE, 16);
    if (is_qlead) cb_push_back(CB_MSK, 2 * K_TOT);
    if (is_hub0) cb_push_back(CB_MR, 4);

    // Wait for NCRISC ctrl -> forward to TRISC
    wait_ge(S_BOOT, 1);
    const uint32_t ctrl_src = cbase(CB_SYNC) + CTRL_SYNC_OFF;
    const uint32_t num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_src)[0];
    cb_reserve_back(CB_CTRL, 1);
    {
        const volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ctrl_src);
        volatile tt_l1_ptr uint32_t* cd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_CTRL));
        for (uint32_t i = 0; i < (CTRL_BYTES >> 2); ++i) cd[i] = cs[i];
    }
    cb_push_back(CB_CTRL, 1);

    const uint8_t* wx = reinterpret_cast<const uint8_t*>(cbase(CB_SYNC) + WIDXY_OFF);
    const uint8_t* wy = wx + 128;

    // Single Boot Barrier across all 110 cores
    if (is_hub0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NCORES - 1);
        *s_ptr(S_SRC_GO) = 1;
        noc_semaphore_set_multicast(s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(wx[WID_HUB0], wy[WID_HUB0], get_semaphore(0)), 1);
        wait_ge(S_GO, 1);
    }

    if (wid == WID_IDLE) {
        return;
    }

    BState st;
    const uint32_t kin_stride = 6 + 6 + 72 + 72;  // 156 bf16 tiles per lane c in C_KIN_W

    // ---- One-time state_emb computation (row 0) on Group 0! ----
    // Use B + B_H_STATE (disjoint from B + B_Q_PEER used by step-0 x_t!) so HUB0 can immediately advance!
    if (is_hub0) {
        ++st.xt_rdy;
        mcast_round(r_g0, B + B_H_STATE, B + B_H_STATE, 2 * T16, S_SRC_BC, S_XT_RDY, st.xt_rdy);
    } else if (g == 0) {
        cb_repoint(CB_W16, B + B_KIN_W, 6, T16);
        cb_repoint(CB_S16, B + B_S16, 3, T16);
        cb_repoint(CB_PART, B + B_KIN_MSK, 1, T32);
        cb_reserve_back(CB_W16, 6);
        cb_reserve_back(CB_S16, 3);
        cb_reserve_back(CB_PART, 1);
        for (uint32_t i = 0; i < 6; ++i) rdp(C_KIN_W, T16, c * kin_stride + i, B + B_KIN_W + i * T16);
        for (uint32_t j = 0; j < 3; ++j) copy_vec64_to_row0(VEC_L1 + VEC_OFF_B0 + j * 64, B + B_S16 + j * T16);
        noc_async_read_barrier();
        cb_push_back(CB_W16, 6);
        cb_push_back(CB_S16, 3);
        cb_push_back(CB_PART, 1);

        cb_repoint(CB_Q_PEER, B + B_H_STATE, 2, T16);
        cb_reserve_back(CB_Q_PEER, 2);
        ++st.xt_rdy;
        wait_ge(S_XT_RDY, st.xt_rdy);
        cb_push_back(CB_Q_PEER, 2);
    }

    // Precompute ebias non-zero bitmask on HUB0 (all 0 on robotwin -> zero soft-float adds!)
    uint64_t ebias_nz_mask = 0;
    if (is_hub0) {
        const volatile tt_l1_ptr uint32_t* eb_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(VEC_L1);
        for (uint32_t l = 0; l < E_L; ++l) {
            for (uint32_t e = 0; e < MOE_E; ++e) {
                if ((eb_u32[l * MOE_E + e] & 0x7FFFFFFFu) != 0u) {
                    ebias_nz_mask |= (1ull << l);
                    break;
                }
            }
        }
    }

    // Precompute 1.0f bf16 col-0 array for Shared Expert
    uint16_t ones_bf16[32];
    for (uint32_t i = 0; i < 32; ++i) ones_bf16[i] = 0x3F80u;

    // ================================================================
    // PHASE 2: N EULER STEPS x 36 SPARSE-MoE LAYERS!
    // ================================================================
    uint32_t gath_tag = 0;
    for (uint32_t s = 0; s < num_steps; ++s) {
        // ---- Step Op 0: K_IN (embed_suffix: action_in_proj -> action_time_mlp_in+silu -> action_time_mlp_out + state_emb!) ----
        if (is_hub0) {
            cb_point(CB_O16, B + B_O16, 4, T16);
            cb_wait_front(CB_O16, 4);
            ++st.xt_rdy;
            mcast_round(r_g0, get_read_ptr(CB_O16), B + B_Q_PEER, 4 * T16, S_SRC_BC, S_XT_RDY, st.xt_rdy);
            cb_pop_front(CB_O16, 4);
        } else if (g == 0) {
            // Read step s's AdaRMS + b_mlp_in_time table (27,840 B) + W_act_in (6 tiles)
            rdp(C_ADA_TAB, ADA_BYTES, s * 8 + c, VEC_L1 + VEC_OFF_ADA);
            cb_repoint(CB_W16, B + B_KIN_W, 6, T16);
            cb_repoint(CB_S16, B + B_S16, 3, T16);
            cb_reserve_back(CB_W16, 6);
            cb_reserve_back(CB_S16, 3);
            for (uint32_t i = 0; i < 6; ++i) rdp(C_KIN_W, T16, c * kin_stride + 6 + i, B + B_KIN_W + i * T16);
            for (uint32_t j = 0; j < 3; ++j) copy_vec64_to_row0(VEC_L1 + VEC_OFF_B0 + (3 + j) * 64, B + B_S16 + j * T16);
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_push_back(CB_W16, 6);
            cb_push_back(CB_S16, 3);

            cb_repoint(CB_Q_PEER, B + B_Q_PEER, 4, T16);
            cb_reserve_back(CB_Q_PEER, 4);
            ++st.xt_rdy;
            wait_ge(S_XT_RDY, st.xt_rdy);
            cb_push_back(CB_Q_PEER, 4);
        }
        // Gather action_emb -> HUB0 -> Group 0
        ++gath_tag;
        kin_gather_mcast(st, wid, g, c, B, XN_BASE, gath_tag, r_g0, wx, wy);

        if (g == 0) {
            // action_time_mlp_in (W_mlpin_act: 72 bf16 tiles + b_mlp_in_time[s]) + silu
            cb_repoint(CB_XN, XN_BASE, RT * E_D, T16);
            cb_repoint(CB_W16, B + B_KIN_W, 72, T16);
            cb_repoint(CB_S16, B + B_S16, 3, T16);
            cb_reserve_back(CB_XN, RT * E_D);
            cb_reserve_back(CB_W16, 72);
            cb_reserve_back(CB_S16, 3);
            for (uint32_t i = 0; i < 72; ++i) rdp(C_KIN_W, T16, c * kin_stride + 12 + i, B + B_KIN_W + i * T16);
            for (uint32_t j = 0; j < 3; ++j) {
                copy_vec64_to_row0(VEC_L1 + VEC_OFF_ADA + (E_L * 4 * E_COLS + j) * 64, B + B_S16 + j * T16);
            }
            noc_async_read_barrier();
            cb_push_back(CB_XN, RT * E_D);
            cb_push_back(CB_W16, 72);
            cb_push_back(CB_S16, 3);
        }
        // Gather z -> HUB0 -> Group 0
        ++gath_tag;
        kin_gather_mcast(st, wid, g, c, B, XN_BASE, gath_tag, r_g0, wx, wy);

        if (g == 0) {
            // action_time_mlp_out (W_mlpout: 72 bf16 tiles + b_mlp_out) * M_ACT_ROWS + CB_STEMB -> CB_XRES!
            cb_repoint(CB_XN, XN_BASE, RT * E_D, T16);
            cb_repoint(CB_W16, B + B_KIN_W, 72, T16);
            cb_repoint(CB_S16, B + B_S16, 3, T16);
            cb_repoint(CB_PART, B + B_KIN_MSK + T32, 2, T32);
            cb_reserve_back(CB_XN, RT * E_D);
            cb_reserve_back(CB_W16, 72);
            cb_reserve_back(CB_S16, 3);
            cb_reserve_back(CB_PART, 2);
            for (uint32_t i = 0; i < 72; ++i) rdp(C_KIN_W, T16, c * kin_stride + 84 + i, B + B_KIN_W + i * T16);
            for (uint32_t j = 0; j < 3; ++j) copy_vec64_to_row0(VEC_L1 + VEC_OFF_B0 + (6 + j) * 64, B + B_S16 + j * T16);
            noc_async_read_barrier();
            cb_push_back(CB_XN, RT * E_D);
            cb_push_back(CB_W16, 72);
            cb_push_back(CB_S16, 3);
            cb_push_back(CB_PART, 2);
        }

        // ---- 36 Sparse-MoE Action Expert Layers ----
        for (uint32_t l = 0; l < E_L; ++l) {
            const uint32_t sl = s * E_L + l;
            const uint32_t tag_l = sl + 1;
            const uint32_t ada_l = VEC_L1 + VEC_OFF_ADA + l * 4 * E_COLS * 64;

            // 1. ADANORM_1 -> HUB0 linked-mcasts CB_XN [48 bf16] to ALL 96 workers
            ++gath_tag;
            do_adanorm_brisc(
                st, wid, g, c, B, XN_BASE, ada_l, gath_tag, true, false,
                r_g0, r_horiz, r_vert, wx, wy);

            // HUB0 asynchronously prefetches W_router[l] (48 KiB) while all 96 workers run QKV/Attn/O_proj!
            if (is_hub0) {
                for (uint32_t k = 0; k < E_D; ++k) {
                    rdp(C_WRTR, T16, l * E_D + k, B + B_H_WRTR + k * T16);
                }
            }

            // 2. QKV + RoPE (all 96 workers) + Prefix KV Read (32 Q-leaders)
            if (wid < 96) {
                // Start async Prefix KV DRAM read on the 32 Q-leaders BEFORE pushing CB_XN so DRAM overlaps QKV compute!
                const uint32_t t0_pre = kv_slice_t0(PT, hh);
                const uint32_t t1_pre = kv_slice_t1(PT, hh);
                const uint32_t kv_l_off = l * MAX_PT * E_NKV;
                if (is_qlead) {
                    for (uint32_t t = t0_pre; t < t1_pre; ++t) {
                        for (uint32_t d = 0; d < E_HD; ++d) {
                            rdp(C_K_ALL, T8, kv_l_off + t * E_NKV + g * E_HD + d, B + B_ATT_KV + (d * K_TOT + t) * T8);
                            rdp(C_V_ALL, T8, kv_l_off + t * E_NKV + g * E_HD + d, B + B_ATT_KV + (4 * K_TOT + t * E_HD + d) * T8);
                        }
                    }
                }

                cb_repoint(CB_XN, XN_BASE, RT * E_D, T16);
                cb_repoint(CB_S16, B + B_S16, 2, T16);
                cb_reserve_back(CB_XN, RT * E_D);
                cb_reserve_back(CB_S16, 2);
                copy_vec64_to_row0(VEC_L1 + (l * 2 + 0) * 64, B + B_S16);
                copy_vec64_to_row0(VEC_L1 + (l * 2 + 1) * 64, B + B_S16 + T16);
                cb_push_back(CB_XN, RT * E_D);
                cb_push_back(CB_S16, 2);

                if (g < 8) {
                    if (c & 1u) {
                        // Odd lane: send Q[d=2,3] (4 bf16 tiles) to even peer c - 1!
                        const uint32_t peer_wid = g * 8 + (c - 1);
                        cb_point(CB_O16, B + B_O16, 4, T16);
                        cb_wait_front(CB_O16, 4);
                        unicast_flag(wx[peer_wid], wy[peer_wid], get_read_ptr(CB_O16), B + B_Q_PEER, 4 * T16, flg_addr(F_QK_OFF), tag_l);
                        cb_pop_front(CB_O16, 4);
                    } else {
                        // Even lane (Q-leader): wait peer Q[d=2,3] -> push to TRISC for RoPE!
                        cb_repoint(CB_Q_PEER, B + B_Q_PEER, 4, T16);
                        cb_reserve_back(CB_Q_PEER, 4);
                        wait_flgs(F_QK_OFF, 0, 1, tag_l);
                        cb_push_back(CB_Q_PEER, 4);

                        // Wait our Prefix KV DRAM read -> unicast our slice to the other 3 Q-leaders in row g!
                        noc_async_read_barrier();
                        *s_ptr(S_SRC_U) = tag_l;
                        for (uint32_t ph = 0; ph < 4; ++ph) {
                            if (ph == hh) continue;
                            const uint32_t pw = g * 8 + (ph << 1);
                            const uint32_t px = wx[pw], py = wy[pw];
                            const uint32_t nt = t1_pre - t0_pre;
                            for (uint32_t d = 0; d < E_HD; ++d) {
                                const uint32_t koff = B + B_ATT_KV + (d * K_TOT + t0_pre) * T8;
                                noc_async_write(koff, get_noc_addr(px, py, koff), nt * T8);
                            }
                            const uint32_t voff = B + B_ATT_KV + (4 * K_TOT + t0_pre * E_HD) * T8;
                            noc_async_write(voff, get_noc_addr(px, py, voff), nt * E_HD * T8);
                            noc_async_write(s_addr(S_SRC_U), get_noc_addr(px, py, flg_addr(F_KVPRE_OFF, hh)), 4);
                        }
                        noc_async_writes_flushed();

                        // Wait for other 3 Q-leaders' Prefix KV + K_suf + V_suf(0,1) -> push CB_KV!
                        for (uint32_t ph = 0; ph < 4; ++ph) {
                            if (ph != hh) wait_flgs(F_KVPRE_OFF, ph, ph + 1, tag_l);
                        }
                        wait_flgs(F_KVSUF_OFF, 0, 3, tag_l);
                        cb_repoint(CB_KV, B + B_ATT_KV, 8 * K_TOT, T8);
                        cb_reserve_back(CB_KV, 8 * K_TOT);
                        cb_push_back(CB_KV, 8 * K_TOT);

                        // Wait FlashAttn output CTX[h, r=0..1, d=0..3] (8 bfp8 tiles) -> gather to row leader (0, g)!
                        cb_point(CB_O8, B + B_O8, 8, T8);
                        cb_wait_front(CB_O8, 8);
                        const uint32_t l1 = get_read_ptr(CB_O8);
                        const uint32_t rlw = g * 8;
                        const uint32_t rlx = wx[rlw], rly = wy[rlw];
                        if (hh == 0) {
                            // Copy our 8 tiles locally into B + B_CTX[r*16 + 0..3]
                            const uint32_t* s0 = reinterpret_cast<const uint32_t*>(l1);
                            uint32_t* d0 = reinterpret_cast<uint32_t*>(B + B_CTX);
                            uint32_t* d1 = reinterpret_cast<uint32_t*>(B + B_CTX + 16 * T8);
                            for (uint32_t i = 0; i < (4 * T8) >> 2; ++i) {
                                d0[i] = s0[i];
                                d1[i] = s0[((4 * T8) >> 2) + i];
                            }
                            asm volatile("fence" ::: "memory");
                        } else {
                            *s_ptr(S_SRC_U) = tag_l;
                            noc_async_write(l1, get_noc_addr(rlx, rly, B + B_CTX + (hh * E_HD) * T8), 4 * T8);
                            noc_async_write(l1 + 4 * T8, get_noc_addr(rlx, rly, B + B_CTX + (16 + hh * E_HD) * T8), 4 * T8);
                            noc_async_write(s_addr(S_SRC_U), get_noc_addr(rlx, rly, flg_addr(F_CTXG_OFF, hh)), 4);
                            noc_async_writes_flushed();
                        }
                        cb_pop_front(CB_O8, 8);
                    }

                    // Row leader (c==0) waits for hh=1..3 -> linked horizontal multicast of 32 bfp8 CTX tiles to row g!
                    if (c == 0) {
                        wait_flgs(F_CTXG_OFF, 1, 4, tag_l);
                        ++st.ctx_rdy;
                        mcast_round(r_mygrp, B + B_CTX, B + B_CTX, 32 * T8, S_SRC_CTX, S_CTX_RDY, st.ctx_rdy);
                    } else {
                        ++st.ctx_rdy;
                        wait_ge(S_CTX_RDY, st.ctx_rdy);
                    }

                    // 3. O_proj (g=0..7, c=0..7)
                    cb_repoint(CB_KV, B + B_CTX, 32, T8);
                    cb_reserve_back(CB_KV, 32);
                    cb_push_back(CB_KV, 32);

                    if (g > 0) {
                        cb_point(CB_O32, B + B_O32, 6, T32);
                        cb_wait_front(CB_O32, 6);
                        unicast_flag(
                            wx[c], wy[c], get_read_ptr(CB_O32), B + B_PART_O + (g - 1) * 6 * T32, 6 * T32,
                            flg_addr(F_PART_O_OFF, g - 1), tag_l);
                        cb_pop_front(CB_O32, 6);
                    } else {
                        cb_repoint(CB_PART, B + B_PART_O, 42, T32);
                        cb_reserve_back(CB_PART, 42);
                        wait_flgs(F_PART_O_OFF, 0, 7, tag_l);
                        cb_push_back(CB_PART, 42);
                    }
                } else if (g == 9) {
                    // K_suf d=2,3 -> unicast to g=8, same lane c!
                    const uint32_t peer_wid = 8 * 8 + c;
                    cb_point(CB_O16, B + B_O16, 4, T16);
                    cb_wait_front(CB_O16, 4);
                    unicast_flag(wx[peer_wid], wy[peer_wid], get_read_ptr(CB_O16), B + B_Q_PEER, 4 * T16, flg_addr(F_QK_OFF), tag_l);
                    cb_pop_front(CB_O16, 4);
                } else if (g == 8) {
                    // K_suf leader: wait g=9 -> TRISC applies RoPE & packs 8 bfp8 tiles [d=0..3, r=0..1] -> send to 4 Q-leaders of row c!
                    cb_repoint(CB_Q_PEER, B + B_Q_PEER, 4, T16);
                    cb_reserve_back(CB_Q_PEER, 4);
                    wait_flgs(F_QK_OFF, 0, 1, tag_l);
                    cb_push_back(CB_Q_PEER, 4);

                    cb_point(CB_O8, B + B_O8, 8, T8);
                    cb_wait_front(CB_O8, 8);
                    const uint32_t l1 = get_read_ptr(CB_O8);
                    *s_ptr(S_SRC_U) = tag_l;
                    for (uint32_t ph = 0; ph < 4; ++ph) {
                        const uint32_t qw = c * 8 + (ph << 1);
                        const uint32_t qx = wx[qw], qy = wy[qw];
                        // l1 stores [d=0: r0,r1 | d=1: r0,r1 | d=2: r0,r1 | d=3: r0,r1] -> 4 contiguous 2-tile writes!
                        for (uint32_t d = 0; d < E_HD; ++d) {
                            noc_async_write(l1 + d * 2 * T8, get_noc_addr(qx, qy, B + B_ATT_KV + (d * K_TOT + PT) * T8), 2 * T8);
                        }
                        noc_async_write(s_addr(S_SRC_U), get_noc_addr(qx, qy, flg_addr(F_KVSUF_OFF, 0)), 4);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O8, 8);
                } else {
                    // g == 10 (V_suf d=0,1) or g == 11 (V_suf d=2,3): 4 bfp8 tiles [r0: d0,d1 | r1: d0,d1] -> 4 Q-leaders of row c!
                    const uint32_t d_off = (g == 10) ? 0u : 2u;
                    const uint32_t f_idx = (g == 10) ? 1u : 2u;
                    cb_point(CB_O8, B + B_O8, 4, T8);
                    cb_wait_front(CB_O8, 4);
                    const uint32_t l1 = get_read_ptr(CB_O8);
                    *s_ptr(S_SRC_U) = tag_l;
                    for (uint32_t ph = 0; ph < 4; ++ph) {
                        const uint32_t qw = c * 8 + (ph << 1);
                        const uint32_t qx = wx[qw], qy = wy[qw];
                        noc_async_write(
                            l1, get_noc_addr(qx, qy, B + B_ATT_KV + (4 * K_TOT + PT * E_HD + d_off) * T8), 2 * T8);
                        noc_async_write(
                            l1 + 2 * T8, get_noc_addr(qx, qy, B + B_ATT_KV + (4 * K_TOT + (PT + 1) * E_HD + d_off) * T8), 2 * T8);
                        noc_async_write(s_addr(S_SRC_U), get_noc_addr(qx, qy, flg_addr(F_KVSUF_OFF, f_idx)), 4);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O8, 4);
                }
            }

            // 4. ADANORM_2 -> HUB0 gathers CB_XN (xn2), multicasts to all 96 workers, AND runs exact fp32 Router Top-4!
            ++gath_tag;
            do_adanorm_brisc(
                st, wid, g, c, B, XN_BASE, ada_l + 6 * 64, gath_tag, true, false,
                r_g0, r_horiz, r_vert, wx, wy);

            if (is_hub0) {
                hub0_router_brisc(st, l, B, XN_BASE, VEC_L1, ebias_nz_mask, r_horiz, r_vert);
                continue;
            }

            // 5. SPARSE MoE + SHARED EXPERT (12 Disjoint 8-Core Groups g=0..11!)
            ++st.rtr_rdy;
            wait_ge(S_RTR_RDY, st.rtr_rdy);
            invalidate_l1_cache();
            asm volatile("" ::: "memory");

            const volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(B + B_RTR_PKG);
            const uint32_t n_active = hdr[0];
            uint32_t my_exp[3] = {0, 0, 0};
            uint32_t my_slot[3] = {0, 0, 0};
            uint32_t n_my = 0;

            // Balanced schedule across 12 groups (Shared Expert hidden on Group 11!):
            if (g == 11) {
                my_exp[n_my] = EXP_SHARED;
                my_slot[n_my] = EXP_SHARED;
                ++n_my;
            } else if (g < n_active) {
                my_exp[n_my] = hdr[1 + g];
                my_slot[n_my] = g;
                ++n_my;
            }
            if (11 + g < n_active) {
                my_exp[n_my] = hdr[1 + 11 + g];
                my_slot[n_my] = 11 + g;
                ++n_my;
            }
            if (g < 9 && 23 + g < n_active) {
                my_exp[n_my] = hdr[1 + 23 + g];
                my_slot[n_my] = 23 + g;
                ++n_my;
            }

            // Wake up local NCRISC immediately to stream ONLY my_exp[0..n_my-1]!
            *s_ptr(S_MOE_N) = n_my;
            for (uint32_t m = 0; m < n_my; ++m) {
                *s_ptr(S_MOE_E0 + m) = my_exp[m];
            }
            asm volatile("fence" ::: "memory");
            *s_ptr(S_MOE_RDY) = sl + 1;

            // Push CB_META + CB_XN (once for all experts of this layer!) to TRISC
            cb_reserve_back(CB_META, 1);
            volatile tt_l1_ptr uint32_t* md = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_META));
            md[0] = n_my;
            for (uint32_t m = 0; m < 3; ++m) md[1 + m] = (m < n_my && my_exp[m] == EXP_SHARED) ? 1u : 0u;
            asm volatile("fence" ::: "memory");
            cb_push_back(CB_META, 1);

            if (n_my > 0) {
                cb_repoint(CB_XN, XN_BASE, RT * E_D, T16);
                cb_reserve_back(CB_XN, RT * E_D);
                cb_push_back(CB_XN, RT * E_D);
            }

            const uint16_t* wt_u16 = reinterpret_cast<const uint16_t*>(B + B_RTR_PKG + RTR_HDR_BYTES);
            const uint32_t glw = g * 8;  // Group leader lane c=0
            const uint32_t glx = wx[glw], gly = wy[glw];

            for (uint32_t m = 0; m < n_my; ++m) {
                const bool is_sh = (my_exp[m] == EXP_SHARED);
                const uint32_t np = is_sh ? 3u : 2u;
                const uint32_t it = is_sh ? SH_I : MOE_I;
                // Ping-pong H_e buffer: Group 0 uses tight 32-tile stride so B_HE0/1 stays < B_PART_M!
                const uint32_t he_stride = (g == 0) ? (32 * T8) : (48 * T8);
                const uint32_t he_addr = B + B_HE0 + (m & 1u) * he_stride;
                const uint32_t mtag = sl * 4 + m + 1;

                // Wait TRISC GU output (2 * np bfp8 tiles: [r=0: 0..np-1 | r=1: 0..np-1]) -> gather to group leader c=0!
                cb_point(CB_O8, B + B_O8, 2 * np, T8);
                cb_wait_front(CB_O8, 2 * np);
                const uint32_t l1 = get_read_ptr(CB_O8);
                if (c == 0) {
                    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(l1);
                    uint32_t* d0 = reinterpret_cast<uint32_t*>(he_addr);
                    uint32_t* d1 = reinterpret_cast<uint32_t*>(he_addr + it * T8);
                    const uint32_t nw = (np * T8) >> 2;
                    for (uint32_t i = 0; i < nw; ++i) {
                        d0[i] = s0[i];
                        d1[i] = s0[nw + i];
                    }
                    asm volatile("fence" ::: "memory");
                } else {
                    *s_ptr(S_SRC_U) = mtag;
                    noc_async_write(l1, get_noc_addr(glx, gly, he_addr + (c * np) * T8), np * T8);
                    noc_async_write(l1 + np * T8, get_noc_addr(glx, gly, he_addr + (it + c * np) * T8), np * T8);
                    noc_async_write(s_addr(S_SRC_U), get_noc_addr(glx, gly, flg_addr(F_HEG_OFF, c)), 4);
                    noc_async_writes_flushed();
                }
                cb_pop_front(CB_O8, 2 * np);

                if (c == 0) {
                    wait_flgs(F_HEG_OFF, 1, 8, mtag);
                    ++st.he_rdy;
                    mcast_round(r_mygrp, he_addr, he_addr, 2 * it * T8, S_SRC_HE, S_HE_RDY, st.he_rdy);
                } else {
                    ++st.he_rdy;
                    wait_ge(S_HE_RDY, st.he_rdy);
                }

                // Populate CB_RWT (col-0 routing weights for expert m) and push CB_KV (H_e) to TRISC!
                cb_repoint(CB_RWT, B + B_RWT, 2, T16);
                cb_repoint(CB_KV, he_addr, 2 * it, T8);
                cb_reserve_back(CB_RWT, 2);
                cb_reserve_back(CB_KV, 2 * it);
                if (is_sh) {
                    fill_col0_bf16(B + B_RWT, ones_bf16);
                    fill_col0_bf16(B + B_RWT + T16, ones_bf16);
                } else {
                    const uint16_t* wptr = wt_u16 + my_slot[m] * 64;
                    fill_col0_bf16(B + B_RWT, wptr);
                    fill_col0_bf16(B + B_RWT + T16, wptr + 32);
                }
                cb_push_back(CB_RWT, 2);
                cb_push_back(CB_KV, 2 * it);
            }

            // 6. Single Cross-Group MoE Reduction -> Group 0, lane c!
            if (g > 0) {
                cb_point(CB_O32, B + B_O32, 6, T32);
                cb_wait_front(CB_O32, 6);
                unicast_flag(
                    wx[c], wy[c], get_read_ptr(CB_O32), B + B_PART_M + (g - 1) * 6 * T32, 6 * T32,
                    flg_addr(F_PART_M_OFF, g - 1), tag_l);
                cb_pop_front(CB_O32, 6);
            } else {
                cb_repoint(CB_PART, B + B_PART_M, 66, T32);
                cb_reserve_back(CB_PART, 66);
                wait_flgs(F_PART_M_OFF, 0, 11, tag_l);
                cb_push_back(CB_PART, 66);
            }
        }  // end 36 layers

        // ---- Step Final: FINAL_NORM (Group 0 + HUB0) + K_OUT + fp32 Euler Update on HUB0! ----
        ++gath_tag;
        do_adanorm_brisc(
            st, wid, g, c, B, XN_BASE, 0, gath_tag, false, true,
            r_g0, r_horiz, r_vert, wx, wy);

        if (is_hub0) {
            cb_repoint(CB_XN, XN_BASE, RT * E_D, T16);
            cb_repoint(CB_W16, B + B_H_WOUT, RT * E_D, T16);
            cb_repoint(CB_S16, B + B_H_BOUT, 2, T16);
            cb_repoint(CB_MR, B + B_H_AMASK, 4, T32);
            cb_reserve_back(CB_XN, RT * E_D);
            cb_reserve_back(CB_W16, RT * E_D);
            cb_reserve_back(CB_S16, 2);
            cb_reserve_back(CB_MR, 4);
            cb_push_back(CB_XN, RT * E_D);
            cb_push_back(CB_W16, RT * E_D);
            cb_push_back(CB_S16, 2);
            cb_push_back(CB_MR, 4);

            if (s + 1 == num_steps) {
                cb_point(CB_O32, B + B_O32, 4, T32);
                cb_wait_front(CB_O32, 4);
                const uint32_t l1 = get_read_ptr(CB_O32);
                const auto out_acc = dram(C_OUT, T32);
                for (uint32_t i = 0; i < 4; ++i) {
                    noc_async_write_page(i, out_acc, l1 + i * T32);
                }
                noc_async_write_barrier();
                cb_pop_front(CB_O32, 4);
            }
        }
    }  // end num_steps

    noc_async_full_barrier();
}
