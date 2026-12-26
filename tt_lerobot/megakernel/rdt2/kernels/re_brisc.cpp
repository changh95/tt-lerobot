// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (RDT2_EXPERT) BRISC (NoC 1):
//   - Boot: broadcast 64B CB_CTRL [num_steps, dt_bits], load permanent L1 14L bfp8 Cross-KV (476 KiB on R_Q),
//     permanent L1 MOD_TAB + EVEC + BOOTW + CPOS + CONST + MSK!
//   - Zero-global-barrier continuous N x 14L denoising exchanges across 88 compute cores + 4 PHUBs + 3 Multi-Hubs (H0/H1/H2)!
#include "api/dataflow/dataflow_api.h"
#include "re_defs.hpp"

using namespace rdt2;
using namespace re;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr auto bacc_tile = TensorAccessorArgs<CT_ACC_TILE>();
constexpr auto bacc_rm = TensorAccessorArgs<bacc_tile.next_compile_time_args_offset()>();

FORCE_INLINE auto bdram_t(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_tile, cra(arg), page); }
FORCE_INLINE auto bdram_r(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_rm, cra(arg), page); }

FORCE_INLINE uint32_t s_addr(uint32_t w) { return cbase(CB_SYNC) + w * STRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* s_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_addr(w));
}
FORCE_INLINE uint32_t s_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *s_ptr(w);
}
FORCE_INLINE void inc_at(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, s_addr(w)), n);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}
FORCE_INLINE void wait_all(uint32_t w0, uint32_t n, uint32_t v) {
    for (uint32_t i = 0; i < n; ++i) {
        wait_ge(w0 + i, v);
    }
}
R2_NOINL void unicast_flag(
    uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t flag_w, uint32_t val) {
    const uint32_t srcw = s_addr(S_SRC0 + 7);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = val;
    if (bytes) {
        noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    }
    noc_async_write(srcw, get_noc_addr(dx, dy, s_addr(flag_w)), 4);
    noc_async_writes_flushed();
}
FORCE_INLINE void expand_row0(uint32_t src64, uint32_t dst_tile) {
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src64);
    volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    volatile tt_l1_ptr uint32_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + 512);
    for (uint32_t i = 0; i < 8; ++i) {
        f0[i] = s[i];
        f1[i] = s[8 + i];
    }
    asm volatile("fence" ::: "memory");
}
FORCE_INLINE void land(uint32_t cb, uint32_t n) {
    cb_reserve_back(cb, n);
    cb_push_back(cb, n);
}

struct Rect {
    uint32_t x0, y0, x1, y1, n;
};
FORCE_INLINE void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flg_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flg_w)), r.n);
    noc_async_writes_flushed();
}

struct Me {
    uint32_t role, x, y, owner_n, kt0, nkt;
    uint32_t px, py, qklx, qkly, rowlx, rowly, sa0x, sa0y, sa1x, sa1y;
    uint32_t phubx, phuby, phub_slot, collx, colly;
    uint32_t ox[4], oy[4];
    uint32_t h0x, h0y, h1x, h1y, h2x, h2y;
    Rect qkrow_others, col_others, rcomp, rffn, rq, rown, rall;
    uint32_t num_steps, mod_base, evec_base;
    bool has(uint32_t b) const { return (role & b) != 0; }
};

Me me;
// Monotonic cumulative generation counters (NEVER reset inside a launch!)
uint32_t g_xt = 0, g_st = 0, g_r = 0, g_xn = 0, g_xn_cred = 0;
uint32_t g_qkr = 0, g_qk_sq = 0, g_q = 0, g_q_mcast = 0, g_sakv = 0, g_pt = 0;
uint32_t g_ctx = 0, g_ctx_cred = 0, g_col = 0, g_w2 = 0, g_part = 0, g_fc2 = 0;

R2_OS void load_args() {
    me.role = rta(A_ROLE);
    me.x = rta(A_X); me.y = rta(A_Y);
    me.owner_n = rta(A_OWNER_N);
    me.kt0 = rta(A_KT0); me.nkt = rta(A_NKT);
    me.px = rta(A_PARTNER_X); me.py = rta(A_PARTNER_Y);
    me.qklx = rta(A_QKLEAD_X); me.qkly = rta(A_QKLEAD_Y);
    me.qkrow_others = {rta(A_QKROW_X0), rta(A_QKROW_Y0), rta(A_QKROW_X1), rta(A_QKROW_Y1), 3};
    me.sa0x = rta(A_SA0_X); me.sa0y = rta(A_SA0_Y);
    me.sa1x = rta(A_SA1_X); me.sa1y = rta(A_SA1_Y);
    me.phubx = rta(A_PHUB_X); me.phuby = rta(A_PHUB_Y); me.phub_slot = rta(A_PHUB_SLOT);
    me.collx = rta(A_COLL_X); me.colly = rta(A_COLL_Y);
    me.col_others = {rta(A_COL_X0), rta(A_COL_Y0), rta(A_COL_X1), rta(A_COL_Y1), 7};
    for (uint32_t i = 0; i < 4; ++i) {
        me.ox[i] = rta(A_OWNX0 + i);
        me.oy[i] = rta(A_OWNY0 + i);
    }
    me.rowlx = rta(A_ROWL_X);
    me.rowly = rta(A_ROWL_Y);
    me.h0x = cra(C_H0_X); me.h0y = cra(C_H0_Y);
    me.h1x = cra(C_H1_X); me.h1y = cra(C_H1_Y);
    me.h2x = cra(C_H2_X); me.h2y = cra(C_H2_Y);
    me.rcomp = {cra(C_RCOMP_X0), cra(C_RCOMP_X0 + 1), cra(C_RCOMP_X0 + 2), cra(C_RCOMP_X0 + 3), 64};
    me.rffn  = {cra(C_RFFN_X0),  cra(C_RFFN_X0 + 1),  cra(C_RFFN_X0 + 2),  cra(C_RFFN_X0 + 3),  88};
    me.rq    = {cra(C_RQ_X0),    cra(C_RQ_X0 + 1),    cra(C_RQ_X0 + 2),    cra(C_RQ_X0 + 3),    32};
    me.rown  = {cra(C_ROWN_X0),  cra(C_ROWN_X0 + 1),  cra(C_ROWN_X0 + 2),  cra(C_ROWN_X0 + 3),  32};
    me.rall  = {cra(C_RALL_X0),  cra(C_RALL_X0 + 1),  cra(C_RALL_X0 + 2),  cra(C_RALL_X0 + 3),  NCORES - 1};
    me.mod_base = cbase(CB_MODL1);
    me.evec_base = me.mod_base + EVEC_OFF;
}

R2_OS void boot() {
    for (uint32_t w = 0; w < S_WORDS; ++w) {
        *s_ptr(w) = 0;
    }
    // Permanently zero all 4 tiles of CB_MOD (rows 1..31 stay 0 forever!)
    volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_MOD));
    for (uint32_t i = 0; i < (4 * T16) / 4; ++i) {
        mp[i] = 0;
    }
    asm volatile("fence" ::: "memory");

    // Load CB_CONST (7 bf16 tiles) on all cores
    cb_reserve_back(CB_CONST, 7);
    const auto cacc = bdram_t(C_CONST, T16);
    for (uint32_t i = 0; i < 7; ++i) {
        noc_async_read_page(i, cacc, get_write_ptr(CB_CONST) + i * T16);
    }

    if (me.has(R_H0)) {
        // Read 64B CB_CTRL [num_steps, dt_bits], fp32 NOISE -> CB_RSTD, fp32 b_fc2 -> CB_CPOS
        const auto cr = bdram_r(C_CTRL, CTRL_BYTES);
        noc_async_read(cr.get_noc_addr(0, 0), cbase(CB_CTRL), CTRL_BYTES);
        cb_reserve_back(CB_RSTD, 1);
        noc_async_read_page(0, bdram_t(C_NOISE, T32), get_write_ptr(CB_RSTD));
        cb_reserve_back(CB_CPOS, 1);
        noc_async_read_page(32, bdram_t(C_CPOS, T32), get_write_ptr(CB_CPOS));
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, 7);
    if (me.has(R_H0)) {
        cb_push_back(CB_RSTD, 1);
        cb_push_back(CB_CPOS, 1);
    }

    // Boot barrier + broadcast CB_CTRL to all cores (unblocks NCRISC continuous weight streaming!)
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(me.h0x, me.h0y, sem_arr), 1);
    if (me.has(R_H0)) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        noc_async_write_multicast(
            cbase(CB_CTRL), mcast_addr(me.rall.x0, me.rall.y0, me.rall.x1, me.rall.y1, cbase(CB_CTRL)),
            CTRL_BYTES, me.rall.n, true);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(
            sem_go, mcast_addr(me.rall.x0, me.rall.y0, me.rall.x1, me.rall.y1, sem_go), me.rall.n);
        noc_async_writes_flushed();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    me.num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_CTRL))[0];
    cb_reserve_back(CB_CTRL, 1);
    cb_push_back(CB_CTRL, 1);

    // Boot-load permanent per-role L1 data (in parallel with NCRISC pre-filling CB_W8!)
    if (me.has(R_COMP64)) {
        const uint32_t cid = me.y * 8 + me.x;  // 0..63
        const auto ev_acc = bdram_r(C_EVEC, 64);
        for (uint32_t s = 0; s < 33; ++s) {
            noc_async_read_page(cid * EVEC_SLOTS + s, ev_acc, me.evec_base + s * 64);
        }
        const uint32_t nbw = me.has(R_OWNER) ? 3u : 2u;
        cb_reserve_back(CB_BOOTW, nbw);
        const auto bw_acc = bdram_t(C_BOOTW, T16);
        for (uint32_t i = 0; i < nbw; ++i) {
            noc_async_read_page(cid * 3 + i, bw_acc, get_write_ptr(CB_BOOTW) + i * T16);
        }
    }
    if (me.has(R_OWNER)) {
        // Load num_steps * 128 compact 64B AdaLN vectors into CB_MODL1 + fp32 C_pos_reg[owner_n] into CB_CPOS!
        const auto mt_acc = bdram_r(C_MOD_TAB, 64);
        const uint32_t nvec = me.num_steps * MOD_VECS;
        for (uint32_t v = 0; v < nvec; ++v) {
            noc_async_read_page(v * E_D + me.owner_n, mt_acc, me.mod_base + v * 64);
        }
        cb_reserve_back(CB_CPOS, 1);
        noc_async_read_page(me.owner_n, bdram_t(C_CPOS, T32), get_write_ptr(CB_CPOS));
    }
    if (me.has(R_Q)) {
        // Load permanent 14L bfp8 Cross-KV chunk (476 KiB) ONCE for ALL N steps!
        // Layout inside CB_KV_L1: layer l -> [K(d=0..3, i=0..nkt-1) at 0..15 | V(i=0..nkt-1, d=0..3) at 16..31]
        cb_reserve_back(CB_KV_L1, KV_L1_TILES);
        const uint32_t kvb = get_write_ptr(CB_KV_L1);
        const auto kacc = bdram_t(C_K_ALL, T8);
        const auto vacc = bdram_t(C_V_ALL, T8);
        const uint32_t g = me.y >> 1;  // KV head 0..3
        for (uint32_t l = 0; l < E_L; ++l) {
            const uint32_t lbase = kvb + l * (2 * MAX_CHT * E_HD) * T8;
            for (uint32_t i = 0; i < me.nkt; ++i) {
                const uint32_t kt = me.kt0 + i;
                const uint32_t p = ((l * E_HKV + g) * MAX_PT + kt) * E_HD;
                for (uint32_t d = 0; d < E_HD; ++d) {
                    noc_async_read_page(p + d, kacc, lbase + (d * me.nkt + i) * T8);
                    noc_async_read_page(p + d, vacc, lbase + (MAX_CHT * E_HD + i * E_HD + d) * T8);
                }
            }
        }
        cb_reserve_back(CB_MSK, MAX_CHT);
        const auto macc = bdram_t(C_MASK, T16);
        for (uint32_t i = 0; i < me.nkt; ++i) {
            noc_async_read_page(me.kt0 + i, macc, get_write_ptr(CB_MSK) + i * T16);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    if (me.has(R_COMP64)) {
        cb_push_back(CB_BOOTW, me.has(R_OWNER) ? 3u : 2u);
    }
    if (me.has(R_OWNER)) {
        cb_push_back(CB_CPOS, 1);
    }
    if (me.has(R_Q)) {
        cb_push_back(CB_KV_L1, KV_L1_TILES);
        cb_push_back(CB_MSK, MAX_CHT);
    }
}

// Push 1..4 compact 64B vectors into CB_MOD (row-0 expanded into pre-zeroed tiles)
FORCE_INLINE void push_mod_1(uint32_t a0) {
    cb_reserve_back(CB_MOD, 4);
    expand_row0(a0, get_write_ptr(CB_MOD));
    cb_push_back(CB_MOD, 4);
}
FORCE_INLINE void push_mod_2(uint32_t a0, uint32_t a1) {
    cb_reserve_back(CB_MOD, 4);
    const uint32_t w = get_write_ptr(CB_MOD);
    expand_row0(a0, w);
    expand_row0(a1, w + T16);
    cb_push_back(CB_MOD, 4);
}

// ------------------------------------------------------------------ Shared zero-barrier exchange primitives
// 1. RMSNorm: Owners (32) -> PHUBs (4) -> H0 -> rstd mcast -> Owners -> XN gather -> H0 -> XN mcast (64 or 88 cores)!
// FULL-CAPACITY INVARIANT: CB_RED (11), CB_IN0 (32), CB_O16 (4), CB_O32 (4) ALWAYS push/pop full capacity so rd_ptr == base!
R2_HOT void do_rms_and_xn(uint32_t step, uint32_t mod_slot_beta, bool to_ffn88) {
    const uint32_t st_v = ++g_st;
    const uint32_t r_v = ++g_r;
    const uint32_t xn_v = ++g_xn;
    const uint32_t ndst = to_ffn88 ? 88u : 64u;
    const Rect& dst_rect = to_ffn88 ? me.rffn : me.rcomp;

    if (me.has(R_OWNER)) {
        cb_wait_front(CB_O32, 4);
        unicast_flag(me.phubx, me.phuby, get_read_ptr(CB_O32), cbase(CB_RED) + me.phub_slot * T32, T32, S_ST0 + me.phub_slot, st_v);
        cb_pop_front(CB_O32, 4);

        wait_ge(S_R_FLAG, r_v);
        land(CB_RSTD, 1);
        const uint32_t mb = me.mod_base + (step * MOD_VECS + mod_slot_beta) * 64;
        push_mod_2(mb, mb + 64);

        cb_wait_front(CB_O16, 4);
        unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_O16), cbase(CB_IN0) + me.owner_n * T16, T16, S_XN0 + me.owner_n, xn_v);
        cb_pop_front(CB_O16, 4);
    } else if (me.has(R_PHUB)) {
        wait_all(S_ST0, 8, st_v);
        land(CB_RED, 11);
        cb_wait_front(CB_O32, 4);
        unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_O32), cbase(CB_RED) + me.phub_slot * T32, T32, S_ST0 + me.phub_slot, st_v);
        cb_pop_front(CB_O32, 4);
    } else if (me.has(R_H0)) {
        wait_all(S_ST0, 4, st_v);
        land(CB_RED, 11);
        cb_wait_front(CB_O32, 4);
        mcast_round(me.rown, get_read_ptr(CB_O32), cbase(CB_RSTD), T32, S_SRC0 + 0, S_R_FLAG, r_v);
        cb_pop_front(CB_O32, 4);

        wait_all(S_XN0, E_D, xn_v);
        g_xn_cred += ndst;
        wait_ge(S_XN_RDY, g_xn_cred);
        mcast_round(dst_rect, cbase(CB_IN0), cbase(CB_IN0), E_D * T16, S_SRC0 + 1, S_XN_FLAG, xn_v);
    }

    if (me.has(to_ffn88 ? R_FFN88 : R_COMP64)) {
        cb_reserve_back(CB_IN0, E_D);
        inc_at(me.h0x, me.h0y, S_XN_RDY);
        wait_ge(S_XN_FLAG, xn_v);
        cb_push_back(CB_IN0, E_D);
    }
}

R2_HOT void do_gather32_to_comp64() {
    const uint32_t xn_v = ++g_xn;
    if (me.has(R_OWNER)) {
        cb_wait_front(CB_O16, 4);
        unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_O16), cbase(CB_IN0) + me.owner_n * T16, T16, S_XN0 + me.owner_n, xn_v);
        cb_pop_front(CB_O16, 4);
    } else if (me.has(R_H0)) {
        wait_all(S_XN0, E_D, xn_v);
        g_xn_cred += 64;
        wait_ge(S_XN_RDY, g_xn_cred);
        mcast_round(me.rcomp, cbase(CB_IN0), cbase(CB_IN0), E_D * T16, S_SRC0 + 1, S_XN_FLAG, xn_v);
    }
    if (me.has(R_COMP64)) {
        cb_reserve_back(CB_IN0, E_D);
        inc_at(me.h0x, me.h0y, S_XN_RDY);
        wait_ge(S_XN_FLAG, xn_v);
        cb_push_back(CB_IN0, E_D);
    }
}

R2_HOT void do_qk_norm_row(uint32_t d, bool is_lead, uint32_t norm_vec_addr) {
    const uint32_t sq_v = ++g_qk_sq;
    const uint32_t r_v = ++g_qkr;
    if (is_lead) {
        cb_wait_front(CB_O32, 4);
        noc_async_write(get_read_ptr(CB_O32), get_noc_addr(me.qklx, me.qkly, cbase(CB_RED)), T32);
        noc_async_write_barrier();
        cb_pop_front(CB_O32, 4);
        wait_all(S_QK0 + 1, 3, sq_v);
        land(CB_RED, 11);

        cb_wait_front(CB_O32, 4);
        wait_ge(S_QKR_RDY, 3 * r_v);
        noc_async_write(get_read_ptr(CB_O32), get_noc_addr(me.qklx, me.qkly, cbase(CB_RSTD)), T32);
        noc_async_write_barrier();
        mcast_round(me.qkrow_others, get_read_ptr(CB_O32), cbase(CB_RSTD), T32, S_SRC0 + 2, S_QKR_FLAG, r_v);
        cb_pop_front(CB_O32, 4);
        land(CB_RSTD, 1);
    } else {
        cb_wait_front(CB_O32, 4);
        unicast_flag(me.qklx, me.qkly, get_read_ptr(CB_O32), cbase(CB_RED) + d * T32, T32, S_QK0 + d, sq_v);
        cb_pop_front(CB_O32, 4);

        cb_reserve_back(CB_RSTD, 1);
        inc_at(me.qklx, me.qkly, S_QKR_RDY);
        wait_ge(S_QKR_FLAG, r_v);
        cb_push_back(CB_RSTD, 1);
    }
    push_mod_1(norm_vec_addr);
}

R2_HOT void do_ctx_dual_hub() {
    const uint32_t cv = ++g_ctx;
    if (me.has(R_QLEAD)) {
        const bool hi = (me.y >= 4);
        const uint32_t hx = hi ? me.h2x : me.h1x;
        const uint32_t hy = hi ? me.h2y : me.h1y;
        const uint32_t slot = me.y & 3u;
        cb_wait_front(CB_O16, 4);
        unicast_flag(hx, hy, get_read_ptr(CB_O16), cbase(CB_IN0) + slot * E_HD * T16, E_HD * T16, S_CTX0 + slot, cv);
        cb_pop_front(CB_O16, 4);
    } else if (me.has(R_H1)) {
        wait_all(S_CTX0, 4, cv);
        g_ctx_cred += 32;
        wait_ge(S_CTX_RDY, g_ctx_cred);
        mcast_round(me.rq, cbase(CB_IN0), cbase(CB_IN0), 16 * T16, S_SRC0 + 3, S_CTX_FLAG, cv);
    } else if (me.has(R_H2)) {
        wait_all(S_CTX0, 4, cv);
        g_ctx_cred += 32;
        wait_ge(S_CTX_RDY, g_ctx_cred);
        mcast_round(me.rown, cbase(CB_IN0), cbase(CB_IN0), 16 * T16, S_SRC0 + 3, S_CTX_FLAG, cv);
    }

    if (me.has(R_Q)) {
        cb_reserve_back(CB_IN0, E_D);
        inc_at(me.h1x, me.h1y, S_CTX_RDY);
        wait_ge(S_CTX_FLAG, cv);
        cb_push_back(CB_IN0, E_D);
    } else if (me.has(R_OWNER)) {
        cb_reserve_back(CB_IN0, E_D);
        inc_at(me.h2x, me.h2y, S_CTX_RDY);
        wait_ge(S_CTX_FLAG, cv);
        cb_push_back(CB_IN0, E_D);
    }
}

}  // namespace

void kernel_main() {
    load_args();
    boot();

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // ==================== Phase 0: act_adaptor (A1 -> A2 -> A3 -> x0 + RMS0 -> XN_sa) ====================
        const uint32_t xv = ++g_xt;
        if (me.has(R_H0)) {
            cb_wait_front(CB_O16, 4);
            wait_ge(S_XT_RDY, 32 * xv);
            mcast_round(me.rown, get_read_ptr(CB_O16), cbase(CB_XT), T16, S_SRC0 + 4, S_XT_FLAG, xv);
            cb_pop_front(CB_O16, 4);
        } else if (me.has(R_OWNER)) {
            cb_reserve_back(CB_XT, 1);
            inc_at(me.h0x, me.h0y, S_XT_RDY);
            wait_ge(S_XT_FLAG, xv);
            cb_push_back(CB_XT, 1);
            push_mod_1(me.evec_base + (EV_BA0 + 0) * 64);
        }
        do_gather32_to_comp64();

        const uint32_t p_a2 = ++g_part;
        if (me.has(R_Q)) {
            cb_wait_front(CB_O32, 4);
            unicast_flag(me.px, me.py, get_read_ptr(CB_O32), cbase(CB_RED), T32, S_PART_FLG, p_a2);
            cb_pop_front(CB_O32, 4);
        } else if (me.has(R_OWNER)) {
            push_mod_1(me.evec_base + (EV_BA0 + 1) * 64);
            wait_ge(S_PART_FLG, p_a2);
            land(CB_RED, 11);
        }
        do_gather32_to_comp64();

        const uint32_t p_a3 = ++g_part;
        if (me.has(R_Q)) {
            cb_wait_front(CB_O32, 4);
            unicast_flag(me.px, me.py, get_read_ptr(CB_O32), cbase(CB_RED), T32, S_PART_FLG, p_a3);
            cb_pop_front(CB_O32, 4);
        } else if (me.has(R_OWNER)) {
            push_mod_1(me.evec_base + (EV_BA0 + 2) * 64);
            wait_ge(S_PART_FLG, p_a3);
            land(CB_RED, 11);
        }
        do_rms_and_xn(s, 0, false);

        // ==================== Phase 1: 14 RDT DiT Blocks (ZERO global barriers!) ====================
        for (uint32_t l = 0; l < E_L; ++l) {
            const uint32_t m0 = l * 9;

            // 1a. Self-Attention QKV + QK-Norm + Self-Attention -> Dual CTX Hubs
            if (me.has(R_Q)) {
                do_qk_norm_row(me.x, me.has(R_QLEAD), me.evec_base + (EV_SA_NQ + l) * 64);
                const uint32_t qv = ++g_q;
                cb_wait_front(CB_O16, 4);
                if (me.has(R_QLEAD)) {
                    noc_async_write(get_read_ptr(CB_O16), get_noc_addr(me.qklx, me.qkly, cbase(CB_Q)), T16);
                    noc_async_write_barrier();
                    cb_pop_front(CB_O16, 4);
                    wait_all(S_Q0 + 1, 3, qv);
                    land(CB_Q, E_HD);
                    const uint32_t sv = ++g_sakv;
                    wait_all(S_SAKV0, 8, sv);
                    land(CB_SA_KV, 2 * E_HD);
                } else {
                    unicast_flag(me.qklx, me.qkly, get_read_ptr(CB_O16), cbase(CB_Q) + me.x * T16, T16, S_Q0 + me.x, qv);
                    cb_pop_front(CB_O16, 4);
                }
            } else if (me.has(R_K)) {
                const uint32_t d = me.x - 4;
                do_qk_norm_row(d, me.has(R_KLEAD), me.evec_base + (EV_SA_NQ + l) * 64);
                const uint32_t sv = ++g_sakv;
                cb_wait_front(CB_O16, 4);
                const uint32_t src = get_read_ptr(CB_O16);
                unicast_flag(me.sa0x, me.sa0y, src, cbase(CB_SA_KV) + d * T16, T16, S_SAKV0 + d, sv);
                unicast_flag(me.sa1x, me.sa1y, src, cbase(CB_SA_KV) + d * T16, T16, S_SAKV0 + d, sv);
                cb_pop_front(CB_O16, 4);
            } else if (me.has(R_V)) {
                const uint32_t d = me.x - 4;
                const uint32_t sv = ++g_sakv;
                cb_wait_front(CB_O16, 4);
                const uint32_t src = get_read_ptr(CB_O16);
                unicast_flag(me.sa0x, me.sa0y, src, cbase(CB_SA_KV) + (E_HD + d) * T16, T16, S_SAKV0 + E_HD + d, sv);
                unicast_flag(me.sa1x, me.sa1y, src, cbase(CB_SA_KV) + (E_HD + d) * T16, T16, S_SAKV0 + E_HD + d, sv);
                cb_pop_front(CB_O16, 4);
            }
            do_ctx_dual_hub();

            // 1b. Self-Attention WO
            const uint32_t p_wo = ++g_part;
            if (me.has(R_Q)) {
                cb_wait_front(CB_O32, 4);
                unicast_flag(me.px, me.py, get_read_ptr(CB_O32), cbase(CB_RED), T32, S_PART_FLG, p_wo);
                cb_pop_front(CB_O32, 4);
            } else if (me.has(R_OWNER)) {
                push_mod_1(me.mod_base + (s * MOD_VECS + m0 + 2) * 64);
                wait_ge(S_PART_FLG, p_wo);
                land(CB_RED, 11);
            }
            do_rms_and_xn(s, m0 + 3, false);

            // 1c. Cross-Attention CQ + Q-RMSNorm + Q mcast (separate g_q_mcast!) + L1-KV Cross-Attn!
            const uint32_t p_cq = ++g_part;
            if (me.has(R_OWNER)) {
                cb_wait_front(CB_O32, 4);
                unicast_flag(me.px, me.py, get_read_ptr(CB_O32), cbase(CB_RED), T32, S_PART_FLG, p_cq);
                cb_pop_front(CB_O32, 4);
            } else if (me.has(R_Q)) {
                wait_ge(S_PART_FLG, p_cq);
                land(CB_RED, 11);
                do_qk_norm_row(me.x, me.has(R_QLEAD), me.evec_base + (EV_CA_NQ + l) * 64);

                const uint32_t qv = ++g_q;
                const uint32_t qmv = ++g_q_mcast;
                cb_wait_front(CB_O16, 4);
                if (me.has(R_QLEAD)) {
                    noc_async_write(get_read_ptr(CB_O16), get_noc_addr(me.qklx, me.qkly, cbase(CB_Q)), T16);
                    noc_async_write_barrier();
                    cb_pop_front(CB_O16, 4);
                    wait_all(S_Q0 + 1, 3, qv);
                    wait_ge(S_Q_RDY, 3 * qmv);
                    mcast_round(me.qkrow_others, cbase(CB_Q), cbase(CB_Q), E_HD * T16, S_SRC0 + 5, S_Q_FLAG, qmv);
                    land(CB_Q, E_HD);

                    const uint32_t pv = ++g_pt;
                    wait_all(S_PT0, 3, pv);
                    land(CB_PART, 12);
                    land(CB_PM, 3);
                    land(CB_PL_IN, 3);
                } else {
                    unicast_flag(me.qklx, me.qkly, get_read_ptr(CB_O16), cbase(CB_Q) + me.x * T16, T16, S_Q0 + me.x, qv);
                    cb_pop_front(CB_O16, 4);

                    cb_reserve_back(CB_Q, E_HD);
                    inc_at(me.qklx, me.qkly, S_Q_RDY);
                    wait_ge(S_Q_FLAG, qmv);
                    cb_push_back(CB_Q, E_HD);

                    const uint32_t pv = ++g_pt;
                    const uint32_t sl = me.x - 1;
                    cb_wait_front(CB_O16, 4);  // O[4]
                    noc_async_write(get_read_ptr(CB_O16), get_noc_addr(me.qklx, me.qkly, cbase(CB_PART) + sl * E_HD * T16), E_HD * T16);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O16, 4);

                    cb_wait_front(CB_O16, 4);  // m[0] in slot 0 of full-cap CB_O16
                    noc_async_write(get_read_ptr(CB_O16), get_noc_addr(me.qklx, me.qkly, cbase(CB_PM) + sl * T16), T16);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O16, 4);

                    cb_wait_front(CB_O32, 4);  // l[0] in slot 0 of full-cap CB_O32 + ordered flag!
                    unicast_flag(me.qklx, me.qkly, get_read_ptr(CB_O32), cbase(CB_PL_IN) + sl * T32, T32, S_PT0 + sl, pv);
                    cb_pop_front(CB_O32, 4);
                }
            }
            do_ctx_dual_hub();

            // 1d. Cross-Attention CWO
            const uint32_t p_cwo = ++g_part;
            if (me.has(R_Q)) {
                cb_wait_front(CB_O32, 4);
                unicast_flag(me.px, me.py, get_read_ptr(CB_O32), cbase(CB_RED), T32, S_PART_FLG, p_cwo);
                cb_pop_front(CB_O32, 4);
            } else if (me.has(R_OWNER)) {
                push_mod_1(me.mod_base + (s * MOD_VECS + m0 + 5) * 64);
                wait_ge(S_PART_FLG, p_cwo);
                land(CB_RED, 11);
            }
            do_rms_and_xn(s, m0 + 6, true);

            // 1e. 88-Core Systolic SwiGLU W13 -> Vertical Column H[8] -> W2 -> Horizontal Row Reduce!
            if (me.has(R_FFN88)) {
                const uint32_t cv = ++g_col;
                cb_wait_front(CB_O16, 4);
                if (me.has(R_COLLEAD)) {
                    noc_async_write(get_read_ptr(CB_O16), get_noc_addr(me.collx, me.colly, cbase(CB_H)), T16);
                    noc_async_write_barrier();
                    cb_pop_front(CB_O16, 4);
                    wait_all(S_COL0 + 1, 7, cv);
                    wait_ge(S_COL_RDY, 7 * cv);
                    mcast_round(me.col_others, cbase(CB_H), cbase(CB_H), 8 * T16, S_SRC0 + 6, S_COL_FLAG, cv);
                    land(CB_H, 8);
                } else {
                    unicast_flag(me.collx, me.colly, get_read_ptr(CB_O16), cbase(CB_H) + me.y * T16, T16, S_COL0 + me.y, cv);
                    cb_pop_front(CB_O16, 4);

                    cb_reserve_back(CB_H, 8);
                    inc_at(me.collx, me.colly, S_COL_RDY);
                    wait_ge(S_COL_FLAG, cv);
                    cb_push_back(CB_H, 8);
                }

                const uint32_t wv = ++g_w2;
                cb_wait_front(CB_O32, 4);
                const uint32_t psrc = get_read_ptr(CB_O32);
                for (uint32_t k = 0; k < 4; ++k) {
                    unicast_flag(me.ox[k], me.oy[k], psrc + k * T32, cbase(CB_RED) + me.x * T32, T32, S_W20 + me.x, wv);
                }
                cb_pop_front(CB_O32, 4);

                if (me.has(R_OWNER)) {
                    push_mod_1(me.mod_base + (s * MOD_VECS + m0 + 8) * 64);
                    wait_all(S_W20, 11, wv);
                    land(CB_RED, 11);
                }
            }

            do_rms_and_xn(s, (l + 1 < E_L) ? (m0 + 9) : 126u, false);
        }

        // ==================== Phase 2: Fused 64-Core FC1 -> FC2 -> Euler Update on H0! ====================
        const uint32_t fv = ++g_fc2;
        if (me.has(R_COMP64)) {
            push_mod_2(me.evec_base + EV_BFC1 * 64, me.evec_base + (EV_BFC1 + 1) * 64);
            cb_wait_front(CB_O32, 4);
            if (me.has(R_QLEAD)) {
                noc_async_write(get_read_ptr(CB_O32), get_noc_addr(me.rowlx, me.rowly, cbase(CB_RED)), T32);
                noc_async_write_barrier();
                cb_pop_front(CB_O32, 4);
                wait_all(S_FC20 + 1, 7, fv);
                land(CB_RED, 11);
                cb_wait_front(CB_O32, 4);
                unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_O32), cbase(CB_RED) + me.y * T32, T32, S_FC20 + me.y, fv);
                cb_pop_front(CB_O32, 4);
            } else {
                unicast_flag(me.rowlx, me.rowly, get_read_ptr(CB_O32), cbase(CB_RED) + me.x * T32, T32, S_FC20 + me.x, fv);
                cb_pop_front(CB_O32, 4);
            }
        } else if (me.has(R_H0)) {
            wait_all(S_FC20, 8, fv);
            land(CB_RED, 11);
        }
    }

    if (me.has(R_H0)) {
        cb_wait_front(CB_O32, 4);
        noc_async_write_page(0, bdram_t(C_OUT, T32), get_read_ptr(CB_O32));
        noc_async_write_barrier();
        cb_pop_front(CB_O32, 4);
    }
}
