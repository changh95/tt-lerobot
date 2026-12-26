// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EO1_DENOISE_LOOP) BRISC (NoC 1):
//   - Boot: broadcast 64B CB_CTRL [num_steps, dt_bits] (unblocks NCRISC!), load permanent CB_CONST, CB_ROPE,
//     CB_MSK, CB_BOOTW, CB_BOUT, CB_GAM (Owner gammas + per-step fused biases + Q/V biases)!
//   - Zero-global-barrier continuous N x 36L exchanges across 88 compute cores + 4 PHUBs + 4 KV feeders + 3 Hubs!
#include "api/dataflow/dataflow_api.h"
#include "ed_defs.hpp"

using namespace eo1;
using namespace ed;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t NKT = PT + 1;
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
    for (uint32_t i = 0; i < n; ++i) wait_ge(w0 + i, v);
}
EO_NOINL void unicast_flag(
    uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t flag_w, uint32_t val) {
    const uint32_t srcw = s_addr(S_SRC0 + 11);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = val;
    if (bytes) noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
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
FORCE_INLINE Rect load_rect(uint32_t cra0) {
    return {cra(cra0), cra(cra0 + 1), cra(cra0 + 2), cra(cra0 + 3), cra(cra0 + 4)};
}
FORCE_INLINE void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flg_w, uint32_t val) {
    if (bytes) noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flg_w)), r.n);
    noc_async_writes_flushed();
}

struct Me {
    uint32_t role, x, y, owner_id, qkv_h;
    uint32_t phubx, phuby, phub_slot;
    uint32_t collx, colly, leftx, lefty;
    uint32_t kvkx, kvky, kvvx, kvvy, rkx, rky, rvx, rvy;
    uint32_t h0x, h0y, h1x, h1y, h2x, h2y;
    Rect rown, rqkv, r88, qg0, qg1, rall;
    uint32_t num_steps, gam_base;
    bool has(uint32_t b) const { return (role & b) != 0; }
};

Me me;
// Monotonic cumulative generation counters (NEVER reset inside a launch!)
uint32_t g_xt = 0, g_st = 0, g_r = 0, g_xn = 0, g_xn_cred = 0;
uint32_t g_kv = 0, g_ctx1 = 0, g_ctx2 = 0, g_ctx1_c = 0, g_ctx2_c = 0, g_col = 0, g_htok = 0, g_hflg = 0;

EO_OS void load_args() {
    me.role = rta(A_ROLE);
    me.x = rta(A_X); me.y = rta(A_Y);
    me.owner_id = rta(A_OWNER_ID);
    me.qkv_h = rta(A_QKV_H);
    me.phubx = rta(A_PHUB_X); me.phuby = rta(A_PHUB_Y); me.phub_slot = rta(A_PHUB_SLOT);
    me.collx = rta(A_COLL_X); me.colly = rta(A_COLL_Y);
    me.leftx = rta(A_LEFT_X); me.lefty = rta(A_LEFT_Y);
    me.kvkx = rta(A_KVK_X); me.kvky = rta(A_KVK_Y);
    me.kvvx = rta(A_KVV_X); me.kvvy = rta(A_KVV_Y);
    me.rkx = rta(A_RK_X); me.rky = rta(A_RK_Y);
    me.rvx = rta(A_RV_X); me.rvy = rta(A_RV_Y);
    me.h0x = cra(C_H0_X); me.h0y = cra(C_H0_Y);
    me.h1x = cra(C_H1_X); me.h1y = cra(C_H1_Y);
    me.h2x = cra(C_H2_X); me.h2y = cra(C_H2_Y);
    me.rown = load_rect(C_ROWN_X0);
    me.rqkv = load_rect(C_RQKV_X0);
    me.r88  = load_rect(C_R88_X0);
    me.qg0  = load_rect(C_QG0_X0);
    me.qg1  = load_rect(C_QG1_X0);
    me.rall = load_rect(C_RALL_X0);
    me.gam_base = cbase(CB_GAM);
}

EO_OS void boot() {
    const uint32_t S = cbase(CB_SCRATCH);
    cb_point(CB_IN08, S + L1_S_H, L_I, T16);
    cb_point(CB_K_PREF, S + L1_S_KPREF, NKT * L_HD, T16);
    cb_point(CB_V_PREF, S + L1_S_VPREF, NKT * L_HD, T16);
    for (uint32_t w = 0; w < S_WORDS; ++w) *s_ptr(w) = 0;
    volatile tt_l1_ptr uint32_t* bp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_BIAS));
    for (uint32_t i = 0; i < (4 * T16) / 4; ++i) bp[i] = 0;
    asm volatile("fence" ::: "memory");

    // Load CB_CONST (5 bf16 tiles) on all cores
    cb_reserve_back(CB_CONST, 5);
    const auto cacc = bdram_t(C_CONST, T16);
    for (uint32_t i = 0; i < 5; ++i) noc_async_read_page(i, cacc, get_write_ptr(CB_CONST) + i * T16);

    if (me.has(R_H0)) {
        const auto cr = bdram_r(C_CTRL, CTRL_BYTES);
        noc_async_read(cr.get_noc_addr(0, 0), cbase(CB_CTRL), CTRL_BYTES);
        cb_reserve_back(CB_RSTD, 1);
        noc_async_read_page(0, bdram_t(C_NOISE, T32), get_write_ptr(CB_RSTD));
        cb_reserve_back(CB_BOUT, 1);
        noc_async_read_page(0, bdram_t(C_BOUT, T32), get_write_ptr(CB_BOUT));
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, 5);
    if (me.has(R_H0)) {
        cb_push_back(CB_RSTD, 1);
        cb_push_back(CB_BOUT, 1);
    }

    // Boot barrier + broadcast CB_CTRL to ALL cores (unblocks NCRISC continuous depth-4 trid streaming!)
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

    // Boot-load permanent per-role L1 data (overlapped with NCRISC pre-filling CB_W8!)
    if (me.has(R_OWNER)) {
        const auto gacc = bdram_r(C_GAM, 64);
        const uint32_t c0 = me.owner_id * 2;
        for (uint32_t ni = 0; ni < 73; ++ni) {
            noc_async_read_page(ni * L_D + c0 + 0, gacc, me.gam_base + (ni * 2 + 0) * 64);
            noc_async_read_page(ni * L_D + c0 + 1, gacc, me.gam_base + (ni * 2 + 1) * 64);
        }
        const auto bsacc = bdram_r(C_BSTEP, 64);
        for (uint32_t s = 0; s < me.num_steps; ++s) {
            noc_async_read_page(s * L_D + c0 + 0, bsacc, me.gam_base + ((GAM_OWN_BSTEP + s) * 2 + 0) * 64);
            noc_async_read_page(s * L_D + c0 + 1, bsacc, me.gam_base + ((GAM_OWN_BSTEP + s) * 2 + 1) * 64);
        }
        const auto btacc = bdram_r(C_BTOUT, 64);
        noc_async_read_page(c0 + 0, btacc, me.gam_base + (GAM_OWN_BTOUT * 2 + 0) * 64);
        noc_async_read_page(c0 + 1, btacc, me.gam_base + (GAM_OWN_BTOUT * 2 + 1) * 64);

        cb_reserve_back(CB_BOOTW, 4);
        const auto bwacc = bdram_t(C_BOOTW, T16);
        for (uint32_t i = 0; i < 4; ++i)
            noc_async_read_page(me.owner_id * 4 + i, bwacc, get_write_ptr(CB_BOOTW) + i * T16);
    }
    if (me.has(R_Q) || me.has(R_K)) {
        cb_reserve_back(CB_ROPE, 8);
        const auto racc = bdram_t(C_ACT_ROPE, T16);
        for (uint32_t i = 0; i < 8; ++i) noc_async_read_page(i, racc, get_write_ptr(CB_ROPE) + i * T16);
    }
    if (me.has(R_Q)) {
        const auto bacc = bdram_r(C_BVEC, 64);
        for (uint32_t l = 0; l < L_DEPTH; ++l)
            for (uint32_t d = 0; d < L_HD; ++d)
                noc_async_read_page(l * BV_LAY + BV_BQ + me.qkv_h * L_HD + d, bacc, me.gam_base + GAM_QKV_OFF + (l * 4 + d) * 64);
        cb_reserve_back(CB_MSK, NKT);
        const auto macc = bdram_t(C_DEN_MASK, T16);
        for (uint32_t i = 0; i < NKT; ++i) noc_async_read_page(i, macc, get_write_ptr(CB_MSK) + i * T16);
    }
    if (me.has(R_V)) {
        const uint32_t g = me.qkv_h - L_HQ - L_HKV;
        const auto bacc = bdram_r(C_BVEC, 64);
        for (uint32_t l = 0; l < L_DEPTH; ++l)
            for (uint32_t d = 0; d < L_HD; ++d)
                noc_async_read_page(l * BV_LAY + BV_BV + g * L_HD + d, bacc, me.gam_base + GAM_QKV_OFF + (l * 4 + d) * 64);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    if (me.has(R_OWNER)) cb_push_back(CB_BOOTW, 4);
    if (me.has(R_Q) || me.has(R_K)) cb_push_back(CB_ROPE, 8);
    if (me.has(R_Q)) cb_push_back(CB_MSK, NKT);
}

FORCE_INLINE void push_bias_2(uint32_t a0, uint32_t a1) {
    cb_reserve_back(CB_BIAS, 4);
    const uint32_t w = get_write_ptr(CB_BIAS);
    expand_row0(a0, w);
    expand_row0(a1, w + T16);
    cb_push_back(CB_BIAS, 4);
}
FORCE_INLINE void push_bias_4(uint32_t a0) {
    cb_reserve_back(CB_BIAS, 4);
    const uint32_t w = get_write_ptr(CB_BIAS);
    for (uint32_t d = 0; d < 4; ++d) expand_row0(a0 + d * 64, w + d * T16);
    cb_push_back(CB_BIAS, 4);
}

// ------------------------------------------------------------------ Shared zero-barrier exchange primitives
// 1. RMSNorm: Owners (32) -> PHUBs (4) -> H0 -> rstd mcast -> Owners!
//    If bcast_xn: Owners send 2 XN tiles -> H0 -> H0 multicasts 64 tiles to target rect (20 R_QKV or 88 R_ALL88)!
//    If !bcast_xn (final_norm): Owners immediately compute v_part locally and send to PHUBs -> H0!
EO_HOT void do_rms(uint32_t norm_idx, uint32_t target_role, const Rect& target_rect, uint32_t target_ndst, bool bcast_xn) {
    const uint32_t st_v = ++g_st;
    const uint32_t r_v = ++g_r;
    const uint32_t xn_v = bcast_xn ? (++g_xn) : 0u;

    if (me.has(R_OWNER)) {
        cb_wait_front(CB_O32, 4);
        unicast_flag(me.phubx, me.phuby, get_read_ptr(CB_O32), cbase(CB_RED) + me.phub_slot * T32, T32, S_ST0 + me.phub_slot, st_v);
        cb_pop_front(CB_O32, 4);

        wait_ge(S_R_FLAG, r_v);
        land(CB_RSTD, 1);
        const uint32_t gb = me.gam_base + norm_idx * 2 * 64;
        push_bias_2(gb, gb + 64);

        if (bcast_xn) {
            cb_wait_front(CB_O16, 4);
            unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_O16), cbase(CB_IN0) + me.owner_id * 2 * T16, 2 * T16, S_XN0 + me.owner_id, xn_v);
            cb_pop_front(CB_O16, 4);
        }
    } else if (me.has(R_PHUB)) {
        wait_all(S_ST0, 8, st_v);
        land(CB_RED, 8);
        cb_wait_front(CB_O32, 4);
        unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_O32), cbase(CB_RED) + me.phub_slot * T32, T32, S_ST0 + me.phub_slot, st_v);
        cb_pop_front(CB_O32, 4);
    } else if (me.has(R_H0)) {
        wait_all(S_ST0, 4, st_v);
        land(CB_RED, 8);
        cb_wait_front(CB_O32, 4);
        mcast_round(me.rown, get_read_ptr(CB_O32), cbase(CB_RSTD), T32, S_SRC0 + 0, S_R_FLAG, r_v);
        cb_pop_front(CB_O32, 4);

        if (bcast_xn) {
            wait_all(S_XN0, L_DP, xn_v);
            g_xn_cred += target_ndst;
            wait_ge(S_XN_RDY, g_xn_cred);
            mcast_round(target_rect, cbase(CB_IN0), cbase(CB_IN0), L_D * T16, S_SRC0 + 1, S_XN_FLAG, xn_v);
        }
    }

    if (bcast_xn && me.has(target_role)) {
        cb_reserve_back(CB_IN0, L_D);
        inc_at(me.h0x, me.h0y, S_XN_RDY);
        wait_ge(S_XN_FLAG, xn_v);
        cb_push_back(CB_IN0, L_D);
    }
}

EO_HOT void do_gather64_to_owners() {
    const uint32_t xn_v = ++g_xn;
    if (me.has(R_OWNER)) {
        cb_wait_front(CB_O16, 4);
        unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_O16), cbase(CB_IN0) + me.owner_id * 2 * T16, 2 * T16, S_XN0 + me.owner_id, xn_v);
        cb_pop_front(CB_O16, 4);

        cb_reserve_back(CB_IN0, L_D);
        inc_at(me.h0x, me.h0y, S_XN_RDY);
        wait_ge(S_XN_FLAG, xn_v);
        cb_push_back(CB_IN0, L_D);
    } else if (me.has(R_H0)) {
        wait_all(S_XN0, L_DP, xn_v);
        g_xn_cred += L_DP;
        wait_ge(S_XN_RDY, g_xn_cred);
        mcast_round(me.rown, cbase(CB_IN0), cbase(CB_IN0), L_D * T16, S_SRC0 + 1, S_XN_FLAG, xn_v);
    }
}

EO_HOT void do_ctx_dual_hub() {
    const uint32_t cv1 = ++g_ctx1;
    const uint32_t cv2 = ++g_ctx2;
    if (me.has(R_Q)) {
        const bool hi = (me.qkv_h >= 8);
        const uint32_t hx = hi ? me.h2x : me.h1x;
        const uint32_t hy = hi ? me.h2y : me.h1y;
        const uint32_t slot = me.qkv_h & 7u;
        cb_wait_front(CB_O16, 4);
        unicast_flag(hx, hy, get_read_ptr(CB_O16), cbase(CB_IN0) + slot * L_HD * T16, L_HD * T16, S_CTX0 + slot, hi ? cv2 : cv1);
        cb_pop_front(CB_O16, 4);
    } else if (me.has(R_H1)) {
        wait_all(S_CTX0, 8, cv1);
        g_ctx1_c += L_DP;
        wait_ge(S_CTX1_RDY, g_ctx1_c);
        mcast_round(me.rown, cbase(CB_IN0), cbase(CB_IN0), 32 * T16, S_SRC0 + 2, S_CTX1_FLG, cv1);
    } else if (me.has(R_H2)) {
        wait_all(S_CTX0, 8, cv2);
        g_ctx2_c += L_DP;
        wait_ge(S_CTX2_RDY, g_ctx2_c);
        mcast_round(me.rown, cbase(CB_IN0), cbase(CB_IN0) + 32 * T16, 32 * T16, S_SRC0 + 3, S_CTX2_FLG, cv2);
    }

    if (me.has(R_OWNER)) {
        cb_reserve_back(CB_IN0, L_D);
        inc_at(me.h1x, me.h1y, S_CTX1_RDY);
        inc_at(me.h2x, me.h2y, S_CTX2_RDY);
        wait_ge(S_CTX1_FLG, cv1);
        wait_ge(S_CTX2_FLG, cv2);
        cb_push_back(CB_IN0, L_D);
    }
}

}  // namespace

void kernel_main() {
    load_args();
    boot();

    const uint32_t np_gu = me.has(R_ALL88) ? split_we_n(L_GU_Q, me.x) : 0u;
    const uint32_t p0_gu = me.has(R_ALL88) ? split_we_0(L_GU_Q, me.x) : 0u;
    const uint32_t q0_gu = me.has(R_ALL88) ? split_col_0(np_gu, me.y) : 0u;
    const uint32_t qn_gu = me.has(R_ALL88) ? split_col_n(np_gu, me.y) : 0u;

    const auto kacc = bdram_t(C_K_ALL, T16);
    const auto vacc = bdram_t(C_V_ALL, T16);
    const auto aktacc = bdram_t(C_ACT_KTAB, T16);

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // ==================== Phase 0: Folded Action+Time Embed -> RMS(ln1_0) -> XN_attn ====================
        const uint32_t xv = ++g_xt;
        if (me.has(R_H0)) {
            cb_wait_front(CB_O16, 4);
            wait_ge(S_XT_RDY, L_DP * xv);
            mcast_round(me.rown, get_read_ptr(CB_O16), cbase(CB_XT), T16, S_SRC0 + 4, S_XT_FLAG, xv);
            cb_pop_front(CB_O16, 4);
        } else if (me.has(R_OWNER)) {
            cb_reserve_back(CB_XT, 1);
            inc_at(me.h0x, me.h0y, S_XT_RDY);
            wait_ge(S_XT_FLAG, xv);
            cb_push_back(CB_XT, 1);
            const uint32_t bb = me.gam_base + (GAM_OWN_BSTEP + s) * 2 * 64;
            push_bias_2(bb, bb + 64);
        }
        do_gather64_to_owners();
        if (me.has(R_OWNER)) {
            const uint32_t bt = me.gam_base + GAM_OWN_BTOUT * 2 * 64;
            push_bias_2(bt, bt + 64);
        }
        do_rms(0, R_QKV, me.rqkv, L_NQKV_Q, true);

        // ==================== Phase 1: 36 Shared Qwen2.5-VL-3B Layers (ZERO global barriers!) ====================
        for (uint32_t l = 0; l < L_DEPTH; ++l) {
            const uint32_t kvv = ++g_kv;

            // 1a. QKV + Prefix KV DRAM fetch overlapped on Row 8!
            if (me.has(R_KVK)) {
                const uint32_t g = me.qkv_h;
                const uint32_t kb = cbase(CB_K_PREF);
                for (uint32_t t = 0; t < PT; ++t)
                    for (uint32_t d = 0; d < L_HD; ++d)
                        noc_async_read_page(((l * L_HKV + g) * MAX_PT + t) * L_HD + d, kacc, kb + (d * NKT + t) * T16);
                noc_async_read_barrier();
                wait_ge(S_KPREF_RDY, L_GQA * kvv);
                const Rect& qr = (g == 0) ? me.qg0 : me.qg1;
                for (uint32_t d = 0; d < L_HD; ++d) {
                    const uint32_t off = d * NKT * T16;
                    noc_async_write_multicast(kb + off, mcast_addr(qr.x0, qr.y0, qr.x1, qr.y1, kb + off), PT * T16, qr.n, true);
                }
                *s_ptr(S_SRC0 + 5) = kvv;
                noc_semaphore_set_multicast(s_addr(S_SRC0 + 5), mcast_addr(qr.x0, qr.y0, qr.x1, qr.y1, s_addr(S_KPREF_FLG)), qr.n);
                noc_async_writes_flushed();
            } else if (me.has(R_KVV)) {
                const uint32_t g = me.qkv_h;
                const uint32_t vb = cbase(CB_V_PREF);
                for (uint32_t t = 0; t < PT; ++t)
                    for (uint32_t d = 0; d < L_HD; ++d)
                        noc_async_read_page(((l * L_HKV + g) * MAX_PT + t) * L_HD + d, vacc, vb + (t * L_HD + d) * T16);
                noc_async_read_barrier();
                wait_ge(S_VPREF_RDY, L_GQA * kvv);
                const Rect& qr = (g == 0) ? me.qg0 : me.qg1;
                mcast_round(qr, vb, vb, PT * L_HD * T16, S_SRC0 + 6, S_VPREF_FLG, kvv);
            } else if (me.has(R_Q)) {
                push_bias_4(me.gam_base + GAM_QKV_OFF + l * 4 * 64);
                cb_reserve_back(CB_K_PREF, NKT * L_HD);
                cb_reserve_back(CB_V_PREF, NKT * L_HD);
                inc_at(me.kvkx, me.kvky, S_KPREF_RDY);
                inc_at(me.kvvx, me.kvvy, S_VPREF_RDY);
                inc_at(me.rkx, me.rky, S_KACT_RDY);
                inc_at(me.rvx, me.rvy, S_VACT_RDY);
                wait_ge(S_KPREF_FLG, kvv);
                wait_ge(S_VPREF_FLG, kvv);
                wait_ge(S_KACT_FLG, kvv);
                wait_ge(S_VACT_FLG, kvv);
                cb_push_back(CB_K_PREF, NKT * L_HD);
                cb_push_back(CB_V_PREF, NKT * L_HD);
            } else if (me.has(R_K)) {
                const uint32_t g = me.qkv_h - L_HQ;
                cb_reserve_back(CB_TD, L_HD);
                const uint32_t tw = get_write_ptr(CB_TD);
                for (uint32_t d = 0; d < L_HD; ++d)
                    noc_async_read_page((l * L_HKV + g) * L_HD + d, aktacc, tw + d * T16);
                noc_async_read_barrier();
                cb_push_back(CB_TD, L_HD);

                cb_wait_front(CB_O16, 4);
                wait_ge(S_KACT_RDY, L_GQA * kvv);
                const Rect& qr = (g == 0) ? me.qg0 : me.qg1;
                const uint32_t src = get_read_ptr(CB_O16);
                for (uint32_t d = 0; d < L_HD; ++d) {
                    const uint32_t dst = cbase(CB_K_PREF) + (d * NKT + PT) * T16;
                    noc_async_write_multicast(src + d * T16, mcast_addr(qr.x0, qr.y0, qr.x1, qr.y1, dst), T16, qr.n, true);
                }
                *s_ptr(S_SRC0 + 7) = kvv;
                noc_semaphore_set_multicast(s_addr(S_SRC0 + 7), mcast_addr(qr.x0, qr.y0, qr.x1, qr.y1, s_addr(S_KACT_FLG)), qr.n);
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, 4);
            } else if (me.has(R_V)) {
                const uint32_t g = me.qkv_h - L_HQ - L_HKV;
                push_bias_4(me.gam_base + GAM_QKV_OFF + l * 4 * 64);
                cb_wait_front(CB_O16, 4);
                wait_ge(S_VACT_RDY, L_GQA * kvv);
                const Rect& qr = (g == 0) ? me.qg0 : me.qg1;
                const uint32_t dst = cbase(CB_V_PREF) + PT * L_HD * T16;
                mcast_round(qr, get_read_ptr(CB_O16), dst, L_HD * T16, S_SRC0 + 8, S_VACT_FLG, kvv);
                cb_pop_front(CB_O16, 4);
            }

            // 1b. Causal FlashAttn -> Dual CTX Hubs -> W_O -> RMS(ln2_l) -> XN_mlp (88 cores!)
            do_ctx_dual_hub();
            do_rms(2 * l + 1, R_ALL88, me.r88, 8 * NCOL, true);

            // 1c. 88-Core W_GU -> Vertical Column Gather to (x, 0) -> Token-Chained Horizontal Mcast to Owners (bf16 H!)
            if (me.has(R_ALL88)) {
                const uint32_t cv = ++g_col;
                const uint32_t h_bytes = 2 * qn_gu * T16;
                const uint32_t col_dst = cbase(CB_IN08) + (2 * p0_gu + 2 * q0_gu) * T16;
                cb_wait_front(CB_O8, 6);
                if (me.has(R_COLLEAD)) {
                    // Copy own tiles into CB_IN08 slice, wait for y=1..7, then token-chained horizontal mcast!
                    noc_async_write(get_read_ptr(CB_O8), get_noc_addr(me.collx, me.colly, col_dst), h_bytes);
                    noc_async_write_barrier();
                    cb_pop_front(CB_O8, 6);
                    wait_all(S_COL0 + 1, 7, cv);

                    const uint32_t tk = ++g_htok;
                    if (me.x + 1 < NCOL) wait_ge(S_H_TOK, tk);
                    const uint32_t m_off = cbase(CB_IN08) + 2 * p0_gu * T16;
                    const uint32_t m_bytes = 2 * np_gu * T16;
                    noc_async_write_multicast(
                        m_off, mcast_addr(me.rown.x0, me.rown.y0, me.rown.x1, me.rown.y1, m_off), m_bytes, me.rown.n - 1, false);
                    noc_async_write_barrier();
                    if (me.x > 0) {
                        inc_at(me.leftx, me.lefty, S_H_TOK);
                    } else {
                        const uint32_t hv = ++g_hflg;
                        *s_ptr(S_SRC0 + 9) = hv;
                        noc_semaphore_set_multicast(
                            s_addr(S_SRC0 + 9), mcast_addr(me.rown.x0, me.rown.y0, me.rown.x1, me.rown.y1, s_addr(S_H_FLAG)), me.rown.n - 1);
                        noc_async_writes_flushed();
                        *s_ptr(S_H_FLAG) = hv;
                        asm volatile("fence" ::: "memory");
                    }
                } else {
                    unicast_flag(me.collx, me.colly, get_read_ptr(CB_O8), col_dst, h_bytes, S_COL0 + me.y, cv);
                    cb_pop_front(CB_O8, 6);
                }

                if (me.has(R_OWNER)) {
                    const uint32_t hv = (me.x == 0 && me.y == 0) ? g_hflg : ++g_hflg;
                    cb_reserve_back(CB_IN08, L_I);
                    wait_ge(S_H_FLAG, hv);
                    cb_push_back(CB_IN08, L_I);
                }
            }

            // 1d. W_DOWN -> RMS(ln1_{l+1} -> XN_attn, OR final_norm -> local action_out_proj!)
            if (l + 1 < L_DEPTH) {
                do_rms(2 * l + 2, R_QKV, me.rqkv, L_NQKV_Q, true);
            } else {
                do_rms(2 * L_DEPTH, 0, me.rqkv, 0, false);
            }
        }

        // ==================== Phase 2: Fused Action Out Partial Reduce (32 Owners -> 4 PHUBs -> H0 Euler!) ====================
        const uint32_t st_v = ++g_st;
        if (me.has(R_OWNER)) {
            cb_wait_front(CB_O32, 4);
            unicast_flag(me.phubx, me.phuby, get_read_ptr(CB_O32), cbase(CB_RED) + me.phub_slot * T32, T32, S_ST0 + me.phub_slot, st_v);
            cb_pop_front(CB_O32, 4);
        } else if (me.has(R_PHUB)) {
            wait_all(S_ST0, 8, st_v);
            land(CB_RED, 8);
            cb_wait_front(CB_O32, 4);
            unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_O32), cbase(CB_RED) + me.phub_slot * T32, T32, S_ST0 + me.phub_slot, st_v);
            cb_pop_front(CB_O32, 4);
        } else if (me.has(R_H0)) {
            wait_all(S_ST0, 4, st_v);
            land(CB_RED, 8);
        }
    }

    if (me.has(R_H0)) {
        cb_wait_front(CB_O32, 4);
        noc_async_write_page(0, bdram_t(C_OUT, T32), get_read_ptr(CB_O32));
        noc_async_write_barrier();
        cb_pop_front(CB_O32, 4);
    }
}
