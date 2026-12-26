// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (W05_EXPERT) BRISC (NoC 1): zero-global-barrier 64-core dataflow + 8:1 GQA dedup KV prefetch!
#include "api/dataflow/dataflow_api.h"
#include "we_defs.hpp"

using namespace w05;
using namespace we;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t MAX_CHT = get_compile_time_arg_val(CT_MAX_CHT);
constexpr uint32_t KV_CAP = 2 * MAX_CHT * E_HD;

constexpr auto bacc_tile = TensorAccessorArgs<CT_ACC>();
constexpr auto bacc_rm = TensorAccessorArgs<bacc_tile.next_compile_time_args_offset()>();

FORCE_INLINE auto bdram_t(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_tile, cra(arg), page); }
FORCE_INLINE auto bdram_r(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_rm, cra(arg), page); }
W5_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, bdram_t(arg, z), l1);
}
W5_NOINL void rdp_rm(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, bdram_r(arg, z), l1);
}
W5_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_write_page(page, bdram_t(arg, z), l1);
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
FORCE_INLINE void write_to(uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t bytes) {
    noc_async_write(src, get_noc_addr(x, y, dst), bytes);
}
W5_NOINL void unicast_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes,
                           uint32_t flag_word, uint32_t v) {
    const uint32_t srcw = s_addr(S_SRC0 + 7);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write(src, get_noc_addr(dx, dy, dst), bytes);
    noc_async_write(srcw, get_noc_addr(dx, dy, s_addr(flag_word)), 4);
    noc_async_writes_flushed();
}
FORCE_INLINE void land(uint32_t cb, uint32_t cap) {
    cb_reserve_back(cb, cap);
    cb_push_back(cb, cap);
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

struct Rect {
    uint32_t x0, y0, x1, y1, n;
};

FORCE_INLINE void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flag_w, uint32_t val) {
    if (bytes) noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n);
    noc_async_writes_flushed();
}

FORCE_INLINE void mcast_loopback(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flag_w, uint32_t val) {
    if (bytes) noc_async_write_multicast_loopback_src(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast_loopback_src(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n);
    noc_async_writes_flushed();
}

struct Me {
    uint32_t role, x, y, qh, att_g, att_c, kt0, chn, npre;
    uint32_t qleadx, qleady, kvredx, kvredy, kvgx, kvgy, ksv_self;
    uint32_t ksmx, ksmy, vsmx, vsmy, kvleadx, kvleady, op1x, op1y;
    uint32_t owner_n, phubx, phuby, phub_slot, rlx, rly, kvbv_row;
    uint32_t ox[4], oy[4];
    uint32_t h0x, h0y, h1x, h1y, h2x, h2y;
    Rect qrow_all, qrow_others, ksv_rect, kvcol, mrow, rcomp, rlo, rown, rall;
    uint32_t num_steps, ngen;
    uint32_t gam_base, bstep_base, qbv_base, kvbv_base;
    bool has(uint32_t b) const { return (role & b) != 0; }
};

Me me;
bool kv_pending = false;
uint32_t kv_n = 0;

W5_OS void load_args() {
    me.role = rta(A_ROLE);
    me.x = rta(A_X); me.y = rta(A_Y);
    me.qh = rta(A_QH); me.att_g = rta(A_ATT_G); me.att_c = rta(A_ATT_C);
    me.kt0 = rta(A_KT0); me.chn = rta(A_CHN); me.npre = rta(A_NPRE);
    me.qleadx = rta(A_QLEAD_X); me.qleady = rta(A_QLEAD_Y);
    me.qrow_all = {rta(A_QROW_X0), rta(A_QROW_Y0), rta(A_QROW_X1), rta(A_QROW_Y1), 4};
    me.qrow_others = {rta(A_QROW_X0), rta(A_QROW_Y0), rta(A_QROW_X1), rta(A_QROW_Y1), 3};
    me.kvredx = rta(A_KVRED_X); me.kvredy = rta(A_KVRED_Y);
    me.kvgx = rta(A_KVG_X); me.kvgy = rta(A_KVG_Y);
    me.ksv_rect = {rta(A_KSV_X0), rta(A_KSV_Y0), rta(A_KSV_X1), rta(A_KSV_Y1), 8};
    me.ksv_self = rta(A_KSV_SELF);
    me.ksmx = rta(A_KSM_X); me.ksmy = rta(A_KSM_Y);
    me.vsmx = rta(A_VSM_X); me.vsmy = rta(A_VSM_Y);
    me.kvleadx = rta(A_KVLEAD_X); me.kvleady = rta(A_KVLEAD_Y);
    me.kvcol = {rta(A_KVCOL_X0), rta(A_KVCOL_Y0), rta(A_KVCOL_X1), rta(A_KVCOL_Y1), 7};
    me.op1x = rta(A_OP1_X); me.op1y = rta(A_OP1_Y);
    me.owner_n = rta(A_OWNER_N);
    me.phubx = rta(A_PHUB_X); me.phuby = rta(A_PHUB_Y); me.phub_slot = rta(A_PHUB_SLOT);
    me.rlx = rta(A_ROWL_X); me.rly = rta(A_ROWL_Y);
    me.mrow = {rta(A_MROW_X0), rta(A_MROW_Y0), rta(A_MROW_X1), rta(A_MROW_Y1), 7};
    for (uint32_t i = 0; i < 4; ++i) { me.ox[i] = rta(A_OWNX0 + i); me.oy[i] = rta(A_OWNY0 + i); }
    me.kvbv_row = rta(A_KVBV_ROW);

    me.h0x = cra(C_H0_X); me.h0y = cra(C_H0_Y);
    me.h1x = cra(C_H1_X); me.h1y = cra(C_H1_Y);
    me.h2x = cra(C_H2_X); me.h2y = cra(C_H2_Y);
    me.rcomp = {cra(C_RCOMP_X0), cra(C_RCOMP_X0 + 1), cra(C_RCOMP_X0 + 2), cra(C_RCOMP_X0 + 3), 64};
    me.rlo   = {cra(C_RLO_X0),   cra(C_RLO_X0 + 1),   cra(C_RLO_X0 + 2),   cra(C_RLO_X0 + 3),   32};
    me.rown  = {cra(C_ROWN_X0),  cra(C_ROWN_X0 + 1),  cra(C_ROWN_X0 + 2),  cra(C_ROWN_X0 + 3),  32};
    me.rall  = {cra(C_RALL_X0),  cra(C_RALL_X0 + 1),  cra(C_RALL_X0 + 2),  cra(C_RALL_X0 + 3),  NCORES - 1};

    me.gam_base   = cbase(CB_SYNC) + SYNC_BYTES;
    me.bstep_base = me.gam_base + GAM_BYTES;
    me.qbv_base   = me.bstep_base + BSTEP_BYTES;
    me.kvbv_base  = me.qbv_base + QBV_BYTES;
}

// ------------------------------------------------------------------ 8:1 GQA Dedup Overlapped bfp8 KV Prefetch!
void prefetch_kv(uint32_t g) {
    if (!me.has(R_COMPUTE) || me.npre == 0 || g >= me.ngen) return;
    cb_reserve_back(CB_KV, KV_CAP);
    ++kv_n;
    if (!me.has(R_KVREAD)) {
        inc_at(me.kvleadx, me.kvleady, S_KV_RDY);
        kv_pending = true;
        return;
    }
    const uint32_t l = g % E_L;
    const uint32_t dst = cbase(CB_KV);
    const uint32_t npre = me.npre;
    const uint32_t v_base = npre * E_HD;
    const auto ka = bdram_t(C_K_ALL, T8);
    const auto va = bdram_t(C_V_ALL, T8);
    const uint32_t base_pg = (l * E_HKV + me.att_g) * MAX_PT;
    // K in [d, i] order for ONE ct=npre, rt=1, k_steps=4 ROW_MOP Q@K^T; V in [i, d] for ct=4 P@V!
    for (uint32_t i = 0; i < npre; ++i) {
        const uint32_t kt = me.kt0 + i;
        for (uint32_t d = 0; d < E_HD; ++d) {
            const uint32_t pg = (base_pg + kt) * E_HD + d;
            noc_async_read_page(pg, ka, dst + (d * npre + i) * T8);
            noc_async_read_page(pg, va, dst + (v_base + i * E_HD + d) * T8);
        }
    }
    kv_pending = true;
}

void land_kv() {
    if (!kv_pending) return;
    if (me.has(R_KVREAD)) {
        noc_async_read_barrier();
        wait_ge(S_KV_RDY, 7 * kv_n);
        const uint32_t dst = cbase(CB_KV);
        const uint32_t bytes = 2 * me.npre * E_HD * T8;
        mcast_round(me.kvcol, dst, dst, bytes, S_SRC0 + 4, S_KV_FLAG, kv_n);
    } else {
        wait_ge(S_KV_FLAG, kv_n);
    }
    cb_push_back(CB_KV, KV_CAP);
    kv_pending = false;
}

W5_OS void boot_and_prologue() {
    for (uint32_t w = 0; w < S_WORDS; ++w) *s_ptr(w) = 0;
    // Permanently zero CB_MOD (2 tiles) so expand_row0 writes clean row-0 vectors!
    volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_MOD));
    for (uint32_t i = 0; i < (2 * T16) / 4; ++i) mp[i] = 0;
    asm volatile("fence" ::: "memory");

    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    const uint32_t ctrl_l1 = cbase(CB_CTRL);
    cb_reserve_back(CB_CTRL, 1);
    if (me.has(R_H0)) {
        rdp_rm(C_CTRL, CTRL_BYTES, 0, ctrl_l1);
        noc_async_read_barrier();
    }
    noc_semaphore_inc(get_noc_addr(me.h0x, me.h0y, sem_arr), 1);
    if (me.has(R_H0)) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        noc_async_write_multicast(
            ctrl_l1, mcast_addr(me.rall.x0, me.rall.y0, me.rall.x1, me.rall.y1, ctrl_l1), CTRL_BYTES, me.rall.n, true);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(
            sem_go, mcast_addr(me.rall.x0, me.rall.y0, me.rall.x1, me.rall.y1, sem_go), me.rall.n);
        noc_async_writes_flushed();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    me.num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_l1)[0];
    me.ngen = me.num_steps * E_L;
    cb_push_back(CB_CTRL, 1);

    const bool computes = me.has(R_COMPUTE | R_PHUB | R_H0);
    if (computes) {
        cb_reserve_back(CB_CONST, 4);
        const uint32_t a = get_write_ptr(CB_CONST);
        for (uint32_t i = 0; i < 4; ++i) rdp(C_CONST, T16, i, a + i * T16);
    }

    // Resident 1D Action RoPE on R_QLEAD & R_KROPE!
    if (me.has(R_QLEAD | R_KROPE)) {
        cb_reserve_back(CB_TAB, 8);
        const uint32_t a = get_write_ptr(CB_TAB);
        for (uint32_t i = 0; i < 8; ++i) rdp(C_ACT_ROPE, T16, i, a + i * T16);
    }

    // Resident chunk attention masks + compact Q/KV biases on R_COMPUTE
    if (me.has(R_COMPUTE)) {
        cb_reserve_back(CB_MSK, MAX_CHT);
        const uint32_t am = get_write_ptr(CB_MSK);
        for (uint32_t i = 0; i < me.chn; ++i) {
            const uint32_t kt = me.kt0 + i;
            if (kt < PT) {
                rdp(C_PMASK, T16, kt, am + i * T16);
            } else {
                // EXACT lower-triangular CAUSAL action self-attention mask (CST_CAUSAL = page 3 of C_CONST)!
                rdp(C_CONST, T16, CST_CAUSAL, am + i * T16);
            }
        }
        rdp_rm(C_QBV, QBV_BYTES, me.qh * E_HD + me.att_c, me.qbv_base);
        if (me.has(R_LASTCH)) {
            rdp_rm(C_KVBV, KVBV_BYTES, me.kvbv_row, me.kvbv_base);
        }
    }

    // Resident W_in(1) + compact 73 gammas + 16 b_step on R_OWNER
    if (me.has(R_OWNER)) {
        cb_reserve_back(CB_BIAS, 1);
        rdp(C_WIN, T16, me.owner_n, get_write_ptr(CB_BIAS));
        rdp_rm(C_GAM, GAM_BYTES, me.owner_n, me.gam_base);
        rdp_rm(C_BSTEP, BSTEP_BYTES, me.owner_n, me.bstep_base);
    }

    // Resident W_out(32) + initial fp32 noise (via UnpackToDestFp32 CB_RSTD!) on R_H0
    if (me.has(R_H0)) {
        cb_reserve_back(CB_BIAS, E_D);
        const uint32_t ab = get_write_ptr(CB_BIAS);
        for (uint32_t k = 0; k < E_D; ++k) rdp(C_WOUT, T16, k, ab + k * T16);
        cb_reserve_back(CB_RSTD, 1);
        rdp(C_NOISE, T32, 0, cbase(CB_RSTD));
    }

    noc_async_read_barrier();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    if (computes) cb_push_back(CB_CONST, 4);
    if (me.has(R_QLEAD | R_KROPE)) cb_push_back(CB_TAB, 8);
    if (me.has(R_COMPUTE)) {
        // Boot-scan chunk mask tiles once -> bitmask of non-zero tiles in CB_CTRL[31] (skips all-zero prefix masks!)
        uint32_t mbits = 0;
        const uint32_t am = get_write_ptr(CB_MSK);
        for (uint32_t i = 0; i < me.chn; ++i) {
            const volatile tt_l1_ptr uint32_t* p = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(am + i * T16);
            for (uint32_t w = 0; w < T16 / 4; ++w) {
                if (p[w] != 0) {
                    mbits |= (1u << i);
                    break;
                }
            }
        }
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_l1)[31] = mbits;
        asm volatile("fence" ::: "memory");
        cb_push_back(CB_MSK, MAX_CHT);
        prefetch_kv(0);
    }
    if (me.has(R_OWNER)) cb_push_back(CB_BIAS, 1);
    if (me.has(R_H0)) {
        cb_push_back(CB_BIAS, E_D);
        cb_push_back(CB_RSTD, 1);
    }
}

// ------------------------------------------------------------------ Hub H0
W5_OS void run_h0() {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t rstd_dst = cbase(CB_RSTD);
    const uint32_t mod_dst = cbase(CB_MOD);
    uint32_t st_n = 0, xn_arr_n = 0, xn_mcast_n = 0;

    auto do_rstd = [&]() {
        ++st_n;
        wait_all(S_ST0, 4, st_n);
        land(CB_RED, 8);
        cb_wait_front(CB_STO, 1);
        mcast_round(me.rown, get_read_ptr(CB_STO), rstd_dst, T32, S_SRC0 + 1, S_R_FLAG, st_n);
        cb_pop_front(CB_STO, 1);
    };

    auto do_xn_mcast = [&]() {
        ++xn_arr_n;
        ++xn_mcast_n;
        wait_all(S_XN0, E_D, xn_arr_n);
        wait_ge(S_XN_RDY, 64 * xn_mcast_n);
        mcast_round(me.rcomp, in0, in0, E_D * T8, S_SRC0 + 2, S_XN_FLAG, xn_mcast_n);
    };

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // 1. Broadcast bf16(x_t) -> 32 Owners' CB_MOD[0]
        cb_wait_front(CB_QKVO, 1);
        wait_ge(S_XT_RDY, E_D * (s + 1));
        mcast_round(me.rown, get_read_ptr(CB_QKVO), mod_dst, T16, S_SRC0 + 0, S_XT_FLAG, s + 1);
        cb_pop_front(CB_QKVO, 1);

        // 2. Gather silu(x_t @ W_in + b_step[s]) -> multicast to 64 cores for W_3!
        do_xn_mcast();

        // 3. r_in(0) -> XN_in(0)
        do_rstd();
        do_xn_mcast();

        // 4. 36 Action Expert layers
        for (uint32_t l = 0; l < E_L; ++l) {
            do_rstd();       // post_attention_layernorm(l)
            do_xn_mcast();   // XN_mlp(l) -> 64 compute cores
            do_rstd();       // input_layernorm(l+1) or final_norm
            if (l + 1 < E_L) {
                do_xn_mcast();
            } else {
                // H_fin -> local H0 TRISC K_OUT!
                ++xn_arr_n;
                wait_all(S_XN0, E_D, xn_arr_n);
                land(CB_IN0, E_D);
            }
        }
    }

    // Write final Euler x_t (fp32) -> C_OUT!
    cb_wait_front(CB_STO, 1);
    wrp(C_OUT, T32, 0, get_read_ptr(CB_STO));
    noc_async_write_barrier();
    cb_pop_front(CB_STO, 1);
}

// ------------------------------------------------------------------ Hubs H1 & H2 (parallel 32-tile CTX halves!)
W5_OS void run_ctx_hub(const Rect& dst_rect) {
    const uint32_t in0 = cbase(CB_IN0);
    for (uint32_t g = 0; g < me.ngen; ++g) {
        wait_ge(S_CTX_ARR, 8 * (g + 1));
        wait_ge(S_CTX_RDY, 32 * (g + 1));
        mcast_round(dst_rect, in0, in0, E_D * T8, S_SRC0 + 0, S_CTX_FLAG, g + 1);
    }
}

// ------------------------------------------------------------------ 4 Partial RMS Hubs (8 owners -> 1 tile -> H0)
W5_OS void run_phub() {
    const uint32_t total = me.num_steps * RSTD_PER_STEP;
    const uint32_t h0_dst = cbase(CB_RED) + me.phub_slot * T32;
    for (uint32_t t = 0; t < total; ++t) {
        wait_all(S_ST0, 8, t + 1);
        land(CB_RED, 8);
        cb_wait_front(CB_STO, 1);
        unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_STO), h0_dst, T32, S_ST0 + me.phub_slot, t + 1);
        cb_pop_front(CB_STO, 1);
    }
}

// ------------------------------------------------------------------ 64 Compute Cores (x=0..7, y=0..7)
W5_OS void run_compute() {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t mod_l1 = cbase(CB_MOD);
    const uint32_t red_l1 = cbase(CB_RED);
    const uint32_t q_l1 = cbase(CB_Q);
    const uint32_t kvg_l1 = cbase(CB_KVGATH);
    const uint32_t ksv_l1 = cbase(CB_KSV);
    const uint32_t hg_l1 = cbase(CB_HG);
    const uint32_t phub_dst = red_l1 + me.phub_slot * T32;
    uint32_t sq_cnt = 0, r_cnt = 0, xn_ship_cnt = 0, xn_cnt = 0, op_cnt = 0, g = 0;

    auto owner_ship_sq = [&]() {
        ++sq_cnt;
        cb_wait_front(CB_STO, 1);
        unicast_flag(me.phubx, me.phuby, get_read_ptr(CB_STO), phub_dst, T32, S_ST0 + me.phub_slot, sq_cnt);
        cb_pop_front(CB_STO, 1);
    };

    auto owner_recv_rstd_gam = [&](uint32_t gam_idx) {
        ++r_cnt;
        wait_ge(S_R_FLAG, r_cnt);
        cb_reserve_back(CB_MOD, 2);
        expand_row0(me.gam_base + gam_idx * 64, mod_l1);
        cb_push_back(CB_MOD, 2);
        land(CB_RSTD, 1);
    };

    auto owner_ship_xn = [&]() {
        ++xn_ship_cnt;
        cb_wait_front(CB_XS, 1);
        unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_XS), in0 + me.owner_n * T8, T8, S_XN0 + me.owner_n, xn_ship_cnt);
        cb_pop_front(CB_XS, 1);
    };

    auto recv_xn = [&]() {
        ++xn_cnt;
        cb_reserve_back(CB_IN0, E_D);
        inc_at(me.h0x, me.h0y, S_XN_RDY);
        wait_ge(S_XN_FLAG, xn_cnt);
        cb_push_back(CB_IN0, E_D);
    };

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // Phase 0a: x_t @ W_in + b_step[s] -> SiLU -> ship to H0 (32 Owners)
        if (me.has(R_OWNER)) {
            cb_reserve_back(CB_MOD, 2);
            inc_at(me.h0x, me.h0y, S_XT_RDY);
            wait_ge(S_XT_FLAG, s + 1);
            expand_row0(me.bstep_base + s * 64, mod_l1 + T16);
            cb_push_back(CB_MOD, 2);
            owner_ship_xn();
        }

        // Phase 0b: All 64 cores receive h_pre_silu -> W_3 (2-way K-split) -> Owners store XRES + r_in(0) + XN_in(0)!
        recv_xn();
        ++op_cnt;
        if (me.has(R_LO)) {
            cb_wait_front(CB_STO, 1);
            unicast_flag(me.op1x, me.op1y, get_read_ptr(CB_STO), red_l1, T32, S_OPART_ARR, op_cnt);
            cb_pop_front(CB_STO, 1);
        } else {
            wait_ge(S_OPART_ARR, op_cnt);
            land(CB_RED, 8);
            owner_ship_sq();
            owner_recv_rstd_gam(0);  // layer 0 input_layernorm
            owner_ship_xn();
        }

        // 36 Action Expert layers
        for (uint32_t l = 0; l < E_L; ++l, ++g) {
            // Phase 1: Receive XN_in(l) (hiding vertical CB_KV mcast behind H0 gather+mcast!) + push b_q[l] into CB_MOD[0]
            ++xn_cnt;
            cb_reserve_back(CB_IN0, E_D);
            inc_at(me.h0x, me.h0y, S_XN_RDY);
            land_kv();
            wait_ge(S_XN_FLAG, xn_cnt);
            cb_push_back(CB_IN0, E_D);
            cb_reserve_back(CB_MOD, 2);
            expand_row0(me.qbv_base + l * 64, mod_l1);
            cb_push_back(CB_MOD, 2);

            // Phase 2a: Ship Q_raw -> R_QLEAD & ship KV_part -> R_LASTCH (row reducer)
            cb_wait_front(CB_QKVO, 1);
            unicast_flag(me.qleadx, me.qleady, get_read_ptr(CB_QKVO), q_l1 + me.att_c * T16, T16, S_Q0 + me.att_c, g + 1);
            cb_pop_front(CB_QKVO, 1);

            cb_wait_front(CB_STO, 1);
            unicast_flag(me.kvredx, me.kvredy, get_read_ptr(CB_STO), red_l1 + me.att_c * T32, T32, S_KVP0 + me.att_c, g + 1);
            cb_pop_front(CB_STO, 1);

            // Phase 2b: Q gather + exact split-half RoPE on R_QLEAD -> 3-dest mcast to peers!
            // R_LASTCH posts S_Q_RDY immediately and overlaps Phase 2c (KV reduce + K_s RoPE + mcast) with Q_ROPE!
            if (me.has(R_QLEAD)) {
                wait_all(S_Q0, 4, g + 1);
                land(CB_Q, E_HD);
                cb_wait_front(CB_ROT, E_HD);
                wait_ge(S_Q_RDY, 3 * (g + 1));
                mcast_loopback(me.qrow_all, get_read_ptr(CB_ROT), q_l1, E_HD * T16, S_SRC0 + 1, S_Q_FLAG, g + 1);
                cb_pop_front(CB_ROT, E_HD);
                wait_ge(S_Q_FLAG, g + 1);
                land(CB_Q, E_HD);
            } else if (me.has(R_LASTCH)) {
                cb_reserve_back(CB_Q, E_HD);
                inc_at(me.qleadx, me.qleady, S_Q_RDY);
            } else {
                cb_reserve_back(CB_Q, E_HD);
                inc_at(me.qleadx, me.qleady, S_Q_RDY);
                wait_ge(S_Q_FLAG, g + 1);
                cb_push_back(CB_Q, E_HD);
            }

            // Phase 2c: 4-way K/V reduce on R_LASTCH -> gather -> K-RoPE -> mcast K_s & V_s to 8 R_LASTCH targets!
            if (me.has(R_LASTCH)) {
                wait_all(S_KVP0, 4, g + 1);
                cb_reserve_back(CB_MOD, 2);
                expand_row0(me.kvbv_base + l * 64, mod_l1);
                cb_push_back(CB_MOD, 2);
                land(CB_RED, 8);

                cb_wait_front(CB_QKVO, 1);
                unicast_flag(me.kvgx, me.kvgy, get_read_ptr(CB_QKVO), kvg_l1 + (me.y & 3u) * T16, T16, S_KVG0 + (me.y & 3u), g + 1);
                cb_pop_front(CB_QKVO, 1);

                // Signal ready for CB_KSV BEFORE blocking on R_KROPE/R_VGATH (skip self-credit if self is master!)
                cb_reserve_back(CB_KSV, 2 * E_HD);
                if (!me.has(R_KROPE) || me.ksv_self == 0) inc_at(me.ksmx, me.ksmy, S_KSV_RDY);
                if (!me.has(R_VGATH) || me.ksv_self == 0) inc_at(me.vsmx, me.vsmy, S_VSV_RDY);

                if (me.has(R_KROPE)) {
                    wait_all(S_KVG0, 4, g + 1);
                    land(CB_KVGATH, E_HD);
                    cb_wait_front(CB_ROT, E_HD);
                    const uint32_t need = me.ksv_self ? 7u : 8u;
                    wait_ge(S_KSV_RDY, need * (g + 1));
                    if (me.ksv_self) {
                        mcast_loopback(me.ksv_rect, get_read_ptr(CB_ROT), ksv_l1, E_HD * T16, S_SRC0 + 5, S_KS_FLAG, g + 1);
                    } else {
                        mcast_round(me.ksv_rect, get_read_ptr(CB_ROT), ksv_l1, E_HD * T16, S_SRC0 + 5, S_KS_FLAG, g + 1);
                    }
                    cb_pop_front(CB_ROT, E_HD);
                } else if (me.has(R_VGATH)) {
                    wait_all(S_KVG0, 4, g + 1);
                    const uint32_t need = me.ksv_self ? 7u : 8u;
                    wait_ge(S_VSV_RDY, need * (g + 1));
                    if (me.ksv_self) {
                        mcast_loopback(me.ksv_rect, kvg_l1, ksv_l1 + E_HD * T16, E_HD * T16, S_SRC0 + 6, S_VS_FLAG, g + 1);
                    } else {
                        mcast_round(me.ksv_rect, kvg_l1, ksv_l1 + E_HD * T16, E_HD * T16, S_SRC0 + 6, S_VS_FLAG, g + 1);
                    }
                }
            }

            // Phase 3: K_ATTN on ALL 64 cores (16 Q heads x 4 chunks!)
            if (me.has(R_LASTCH)) {
                wait_ge(S_Q_FLAG, g + 1);
                cb_push_back(CB_Q, E_HD);
                wait_ge(S_KS_FLAG, g + 1);
                wait_ge(S_VS_FLAG, g + 1);
                cb_push_back(CB_KSV, 2 * E_HD);
            }

            if (!me.has(R_QLEAD)) {
                const uint32_t slot = me.att_c - 1;
                cb_wait_front(CB_QKVO, 1);  // chunk m
                cb_wait_front(CB_OP, E_HD);
                cb_wait_front(CB_PL, 1);
                const uint32_t srcw = s_addr(S_SRC0 + 7);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = g + 1;
                write_to(get_read_ptr(CB_OP), me.qleadx, me.qleady, cbase(CB_PART) + slot * E_HD * T8, E_HD * T8);
                write_to(get_read_ptr(CB_QKVO), me.qleadx, me.qleady, cbase(CB_PM) + slot * T16, T16);
                write_to(get_read_ptr(CB_PL), me.qleadx, me.qleady, cbase(CB_PL_IN) + slot * T32, T32);
                noc_async_write(srcw, get_noc_addr(me.qleadx, me.qleady, s_addr(S_PT0 + slot)), 4);
                noc_async_writes_flushed();
                cb_pop_front(CB_QKVO, 1);
                cb_pop_front(CB_OP, E_HD);
                cb_pop_front(CB_PL, 1);
            } else {
                cb_reserve_back(CB_PART, 3 * E_HD);
                cb_reserve_back(CB_PM, 3);
                cb_reserve_back(CB_PL_IN, 3);
                wait_all(S_PT0, 3, g + 1);
                cb_push_back(CB_PART, 3 * E_HD);
                cb_push_back(CB_PM, 3);
                cb_push_back(CB_PL_IN, 3);

                cb_wait_front(CB_CTXO, E_HD);
                const bool hi = (me.qh >= 8);
                const uint32_t hx = hi ? me.h2x : me.h1x;
                const uint32_t hy = hi ? me.h2y : me.h1y;
                const uint32_t h_loc = hi ? (me.qh - 8) : me.qh;
                write_to(get_read_ptr(CB_CTXO), hx, hy, in0 + h_loc * E_HD * T8, E_HD * T8);
                inc_at(hx, hy, S_CTX_ARR);
                noc_async_writes_flushed();
                cb_pop_front(CB_CTXO, E_HD);
            }

            // Phase 4: K_O (64-core 2-way K-split) + overlap layer g+1 KV prefetch + post_attention_layernorm!
            ++op_cnt;
            if (me.has(R_LO)) {
                cb_reserve_back(CB_IN0, E_D);
                inc_at(me.h1x, me.h1y, S_CTX_RDY);
                wait_ge(S_CTX_FLAG, g + 1);
                cb_push_back(CB_IN0, E_D);

                prefetch_kv(g + 1);

                cb_wait_front(CB_STO, 1);
                unicast_flag(me.op1x, me.op1y, get_read_ptr(CB_STO), red_l1, T32, S_OPART_ARR, op_cnt);
                cb_pop_front(CB_STO, 1);
            } else {
                cb_reserve_back(CB_IN0, E_D);
                inc_at(me.h2x, me.h2y, S_CTX_RDY);
                wait_ge(S_CTX_FLAG, g + 1);
                cb_push_back(CB_IN0, E_D);

                prefetch_kv(g + 1);

                wait_ge(S_OPART_ARR, op_cnt);
                land(CB_RED, 8);
                owner_ship_sq();
                owner_recv_rstd_gam(2 * l + 1);  // post_attention_layernorm(l)
                owner_ship_xn();
            }

            // Phase 5: K_GU + row H mcast + K_DOWN (all 64 compute cores!)
            recv_xn();
            cb_wait_front(CB_H, 1);
            unicast_flag(me.rlx, me.rly, get_read_ptr(CB_H), hg_l1 + me.x * T8, T8, S_H0 + me.x, g + 1);
            cb_pop_front(CB_H, 1);

            if (me.has(R_ROWLEAD)) {
                wait_all(S_H0, 8, g + 1);
                wait_ge(S_H_RDY, 7 * (g + 1));
                mcast_round(me.mrow, hg_l1, hg_l1, 8 * T8, S_SRC0 + 3, S_H_FLAG, g + 1);
                land(CB_HG, 8);
            } else {
                cb_reserve_back(CB_HG, 8);
                inc_at(me.rlx, me.rly, S_H_RDY);
                wait_ge(S_H_FLAG, g + 1);
                cb_push_back(CB_HG, 8);
            }

            cb_wait_front(CB_DP, 4);
            const uint32_t ldp = get_read_ptr(CB_DP);
            {
                const uint32_t srcw = s_addr(S_SRC0 + 7);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = g + 1;
                for (uint32_t i = 0; i < 4; ++i) {
                    write_to(ldp + i * T32, me.ox[i], me.oy[i], red_l1 + me.y * T32, T32);
                    noc_async_write(srcw, get_noc_addr(me.ox[i], me.oy[i], s_addr(S_DN0 + me.y)), 4);
                }
                noc_async_writes_flushed();
            }
            cb_pop_front(CB_DP, 4);

            // Phase 6: K_DOWN reduce + residual add + next input_layernorm (or final_norm at l==35) on 32 Owners!
            if (me.has(R_OWNER)) {
                wait_all(S_DN0, 8, g + 1);
                land(CB_RED, 8);
                owner_ship_sq();
                owner_recv_rstd_gam(2 * l + 2);  // input_layernorm(l+1) or final_norm(72)
                owner_ship_xn();
            }
        }
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    kv_pending = false;
    kv_n = 0;
    load_args();
    boot_and_prologue();
    if (me.has(R_H0)) {
        run_h0();
    } else if (me.has(R_H1)) {
        run_ctx_hub(me.rlo);
    } else if (me.has(R_H2)) {
        run_ctx_hub(me.rown);
    } else if (me.has(R_PHUB)) {
        run_phub();
    } else if (me.has(R_COMPUTE)) {
        run_compute();
    }
    noc_async_full_barrier();
}
