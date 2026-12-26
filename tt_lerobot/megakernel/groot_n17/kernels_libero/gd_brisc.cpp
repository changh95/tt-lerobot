// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 3 (GR00T_DIT) BRISC (NoC 1): ZERO-global-barrier continuous dataflow engine!
//   - Boot: H0 loads 64B ctrl_buf -> mcasts to all 110 cores -> triggers NCRISC weight prefetch!
//   - Boot once: StateEncoder on Owners 0..47 + H4 -> permanent L1 CB_SFEAT!
//   - N denoising steps: ActionEnc -> 32L DiT (H0 stats/in0, H1 ctx, parallel H2/H3 FF halves, direct K1->Owner
//     partial unicast, shared C_KV_IMG read h->32+h) -> DiTOutputHead -> ActionDec -> Euler on H4!
#include "gd_dm.hpp"

using namespace gdx;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC0>();
FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
GD_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, bdram(arg, z), l1);
}
GD_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_write_page(page, bdram(arg, z), l1);
}

FORCE_INLINE void inc_at(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, s_addr(w)), n);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}
FORCE_INLINE void write_to(uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t bytes) {
    noc_async_write(src, get_noc_addr(x, y, dst), bytes);
}

struct Rect {
    uint32_t x0, y0, x1, y1, n;
};

// Fast linked multicast for strictly sequential hubs (H0, H1, H4 — proven zero temporal overlap!)
GD_NOINL void mcast_linked(const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flag_w,
                           uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n, false);
    noc_async_writes_flushed();
}

// Unlinked multicast for concurrent dual FF hubs (H2 & H3) — physically immune to NOC_1 VC-lock!
GD_NOINL void mcast_unlinked(const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w,
                             uint32_t flag_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, false);
        noc_async_write_barrier();
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n, false);
    noc_async_writes_flushed();
}

struct Me {
    uint32_t role, wid, myx, myy, pairx, pairy, q0x, q0y, q1x, q1y, ktx, kty;
    uint32_t h0x, h0y, h1x, h1y, h2x, h2y, h3x, h3y, h4x, h4y;
    Rect rall, rown, rdec, r64, r100, r16, r32b;
    uint32_t num_steps, nall;
    bool has(uint32_t b) const { return (role & b) != 0; }
};
Me me;

GD_OS void load_args() {
    me.role = rta(A_ROLE);
    me.wid = rta(A_WID);
    me.myx = rta(A_MYX);
    me.myy = rta(A_MYY);
    me.pairx = rta(A_PAIRX);
    me.pairy = rta(A_PAIRY);
    me.q0x = rta(A_Q0X);
    me.q0y = rta(A_Q0Y);
    me.q1x = rta(A_Q1X);
    me.q1y = rta(A_Q1Y);
    me.ktx = rta(A_KTX);
    me.kty = rta(A_KTY);

    me.h0x = cra(C_H0_X);
    me.h0y = cra(C_H0_Y);
    me.h1x = cra(C_H1_X);
    me.h1y = cra(C_H1_Y);
    me.h2x = cra(C_H2_X);
    me.h2y = cra(C_H2_Y);
    me.h3x = cra(C_H3_X);
    me.h3y = cra(C_H3_Y);
    me.h4x = cra(C_H4_X);
    me.h4y = cra(C_H4_Y);
    me.nall = cra(C_N_ALL);
    me.rall = {cra(C_RALL_X0), cra(C_RALL_X0 + 1), cra(C_RALL_X0 + 2), cra(C_RALL_X0 + 3), me.nall - 1};
    me.rown = {cra(C_ROWN_X0), cra(C_ROWN_X0 + 1), cra(C_ROWN_X0 + 2), cra(C_ROWN_X0 + 3), 48};
    me.rdec = {cra(C_RDEC_X0), cra(C_RDEC_X0 + 1), cra(C_RDEC_X0 + 2), cra(C_RDEC_X0 + 3), 32};
    me.r64 = {cra(C_R64_X0), cra(C_R64_X0 + 1), cra(C_R64_X0 + 2), cra(C_R64_X0 + 3), 64};
    me.r100 = {cra(C_R100_X0), cra(C_R100_X0 + 1), cra(C_R100_X0 + 2), cra(C_R100_X0 + 3), 100};
    me.r16 = {cra(C_R16_X0), cra(C_R16_X0 + 1), cra(C_R16_X0 + 2), cra(C_R16_X0 + 3), 16};
    me.r32b = {cra(C_R32B_X0), cra(C_R32B_X0 + 1), cra(C_R32B_X0 + 2), cra(C_R32B_X0 + 3), 32};
}

GD_OS void boot_and_prologue() {
    WAYPOINT("GB00");
    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *s_ptr(w) = 0;
    }
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    const uint32_t ctrl_l1 = cbase(CB_CTRL);
    cb_reserve_back(CB_CTRL, 1);

    if (me.has(R_H0)) {
        rdp(C_CTRL, CTRL_BYTES, 0, ctrl_l1);
        noc_async_read_barrier();
    }
    noc_semaphore_inc(get_noc_addr(me.h0x, me.h0y, sem_arr), 1);
    noc_async_atomic_barrier();
    if (me.has(R_H0)) {
        WAYPOINT("GB01");
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), me.nall);
        invalidate_l1_cache();
        noc_async_write_multicast(
            ctrl_l1, mcast_addr(me.rall.x0, me.rall.y0, me.rall.x1, me.rall.y1, ctrl_l1), CTRL_BYTES, me.rall.n, false);
        noc_async_write_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(
            sem_go, mcast_addr(me.rall.x0, me.rall.y0, me.rall.x1, me.rall.y1, sem_go), me.rall.n, false);
        noc_async_write_barrier();
    }
    WAYPOINT("GB02");
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    me.num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_l1)[0];
    cb_push_back(CB_CTRL, 1);
    WAYPOINT("GB03");

    // Load boot-resident tables
    if (me.has(R_WORK | R_H0 | R_H4)) {
        cb_reserve_back(CB_CONST, N_CONST);
        const uint32_t a = get_write_ptr(CB_CONST);
        for (uint32_t i = 0; i < N_CONST; ++i) {
            rdp(C_CONST, T16, i, a + i * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_CONST, N_CONST);
    }

    if (me.has(R_WORK)) {
        cb_reserve_back(CB_BIAS, BIAS_TILES);
        const uint32_t ab = get_write_ptr(CB_BIAS);
        for (uint32_t i = 0; i < BIAS_TILES; ++i) {
            rdp(C_BIAS, T16, me.wid * BIAS_TILES + i, ab + i * T16);
        }
        if (me.has(R_ATTN)) {
            cb_reserve_back(CB_MSK, 4);
            const uint32_t am = get_write_ptr(CB_MSK);
            const uint32_t qrow = (me.wid >= NHEAD) ? 1u : 0u;
            rdp(C_CT_MSK, T16, qrow * TXT_M + 0, am + 0 * T16);
            rdp(C_CT_MSK, T16, qrow * TXT_M + 1, am + 1 * T16);
            rdp(C_SA_MSK, T16, qrow * SELF_M + 0, am + 2 * T16);
            rdp(C_SA_MSK, T16, qrow * SELF_M + 1, am + 3 * T16);
        }
        if (me.has(R_OWN)) {
            const uint32_t n_ada = (me.num_steps * ADA_VECS_STEP + 31u) >> 5;
            cb_reserve_back(CB_ADA, n_ada);
            const uint32_t aa = get_write_ptr(CB_ADA);
            for (uint32_t i = 0; i < n_ada; ++i) {
                rdp(C_ADA, T16, me.wid * ADA_TILES + i, aa + i * T16);
            }
            cb_reserve_back(CB_RES, 8);
            const uint32_t ar = get_write_ptr(CB_RES);
            for (uint32_t k = 0; k < ACT_T; ++k) {
                rdp(C_AE_W1, T16, me.wid * ACT_T + k, ar + k * T16);
            }
            rdp(C_POSEMB, T16, me.wid * RT + 0, ar + 5 * T16);
            rdp(C_POSEMB, T16, me.wid * RT + 1, ar + 6 * T16);
            // Boot StateEncoder weights into CB_CTX:
            //   - R_DEC (0..31): state[0..4] at [64..68], W1[0..4] at [69..73]
            //   - R_OWN (0..47): W2[0..31] at [32..63] (H4 mcasts h_s into [0..31]!)
            cb_reserve_back(CB_CTX, CTX_CAP);
            const uint32_t ac = get_write_ptr(CB_CTX);
            for (uint32_t k = 0; k < OUT_T; ++k) {
                rdp(C_SE_W2, T16, me.wid * OUT_T + k, ac + (32 + k) * T16);
            }
            if (me.has(R_DEC)) {
                for (uint32_t k = 0; k < ACT_T; ++k) {
                    rdp(C_STATE, T16, k, ac + (64 + k) * T16);
                    rdp(C_SE_W1, T16, me.wid * ACT_T + k, ac + (69 + k) * T16);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_BIAS, BIAS_TILES);
        if (me.has(R_ATTN)) {
            cb_push_back(CB_MSK, 4);
        }
        if (me.has(R_OWN)) {
            const uint32_t n_ada = (me.num_steps * ADA_VECS_STEP + 31u) >> 5;
            cb_push_back(CB_ADA, n_ada);
            cb_push_back(CB_RES, 8);
            cb_push_back(CB_CTX, CTX_CAP);
        }
    }

    if (me.has(R_H4)) {
        cb_reserve_back(CB_WDEC2, OUT_T * ACT_T);
        const uint32_t aw = get_write_ptr(CB_WDEC2);
        for (uint32_t i = 0; i < OUT_T * ACT_T; ++i) {
            rdp(C_DEC_W2, T16, i, aw + i * T16);
        }
        cb_reserve_back(CB_RES, 8);
        const uint32_t ab = get_write_ptr(CB_RES);
        for (uint32_t c = 0; c < ACT_T; ++c) {
            rdp(C_DEC_W2, T16, OUT_T * ACT_T + c, ab + c * T16);
        }
        cb_reserve_back(CB_ADA, RT * ACT_T);
        const uint32_t am = get_write_ptr(CB_ADA);
        for (uint32_t i = 0; i < RT * ACT_T; ++i) {
            rdp(C_OUTMASK, T16, i, am + i * T16);
        }
        // Load initial fp32 noise into CB_A32[35..44] (offset 143 KB, zero overlap with StateEnc CB_CTX[0..31]!).
        // H4 TRISC seeds CB_XT32 & CB_XT from CB_A32 so TRISC is the 100% SOLE producer & consumer of CB_XT32!
        cb_reserve_back(CB_A32, A32_CAP);
        const uint32_t an = get_write_ptr(CB_A32) + A32_S * T32;
        for (uint32_t i = 0; i < RT * ACT_T; ++i) {
            rdp(C_NOISE, T32, i, an + i * T32);
        }
        noc_async_read_barrier();
        cb_push_back(CB_WDEC2, OUT_T * ACT_T);
        cb_push_back(CB_RES, 8);
        cb_push_back(CB_ADA, RT * ACT_T);
        cb_push_back(CB_A32, A32_CAP);
    }
    WAYPOINT("GB04");
}

// ------------------------------------------------------------------ H0: LN Stats + CB_IN0 Hub
GD_OS void run_h0() {
    WAYPOINT("GH00");
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t mu = cbase(CB_MU);
    uint32_t mu_g = 0, in0_arr_g = 0;
    uint32_t g_own = 0, g_64 = 0, g_96 = 0, g_dec = 0;

    auto mcast_own = [&]() {
        WAYPOINT("GH01");
        ++in0_arr_g;
        ++g_own;
        wait_ge(S_IN0_ARR, D_T * in0_arr_g);
        wait_ge(S_RDY_OWN, 48 * g_own);
        mcast_linked(me.rown, in0, in0, IN0_XFER * T8, S_SRC0 + 1, S_FLAG_OWN, g_own);
    };
    auto mcast_64 = [&]() {
        WAYPOINT("GH02");
        ++in0_arr_g;
        ++g_64;
        wait_ge(S_IN0_ARR, D_T * in0_arr_g);
        wait_ge(S_RDY_64, 64 * g_64);
        mcast_linked(me.r64, in0, in0, IN0_XFER * T8, S_SRC0 + 2, S_FLAG_64, g_64);
    };
    auto mcast_96 = [&]() {
        WAYPOINT("GH03");
        ++in0_arr_g;
        ++g_96;
        wait_ge(S_IN0_ARR, D_T * in0_arr_g);
        wait_ge(S_RDY_96, 96 * g_96);
        // Single R_100=(0,0)..(9,9) linked multicast reaches ALL 96 workers (+ 4 idle spares) in 1 shot!
        mcast_linked(me.r100, in0, in0, IN0_XFER * T8, S_SRC0 + 3, S_FLAG_96, g_96);
    };
    auto mcast_dec = [&]() {
        WAYPOINT("GH04");
        ++in0_arr_g;
        ++g_dec;
        wait_ge(S_IN0_ARR, D_T * in0_arr_g);
        wait_ge(S_RDY_DEC, 32 * g_dec);
        mcast_linked(me.rdec, in0, in0, IN0_XFER * T8, S_SRC0 + 5, S_FLAG_DEC, g_dec);
    };

    auto do_ln_round = [&]() {
        WAYPOINT("GH05");
        ++mu_g;
        cb_reserve_back(CB_STAT, A32_CAP);  // 68 % 68 == 0 -> wr_ptr/rd_ptr ALWAYS stay at base 0!
        wait_ge(S_STAT_ARR, D_T * mu_g);
        cb_push_back(CB_STAT, A32_CAP);

        WAYPOINT("GH06");
        cb_wait_front(CB_MU, 4);
        wait_ge(S_MU_RDY, D_T * mu_g);
        mcast_linked(me.rown, mu, mu, 4 * T32, S_SRC0 + 0, S_MU_FLAG, mu_g);
        cb_pop_front(CB_MU, 4);
    };

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // ActionEnc L1 -> L2, L2 -> L3
        mcast_own();
        mcast_own();
        // 32 DiT blocks: each has norm1 (even->R64, odd->R96) + norm3 (->R96)
        for (uint32_t l = 0; l < N_BLOCKS; ++l) {
            do_ln_round();
            if ((l & 1u) == 0u) {
                mcast_64();
            } else {
                mcast_96();
            }
            do_ln_round();
            mcast_96();
        }
        // Final norm_out -> R_DEC (32 Owners 0..31 for proj_out_2!)
        do_ln_round();
        mcast_dec();
    }
    WAYPOINT("GH09");
}

// ------------------------------------------------------------------ H1: Attention CTX Hub (bfp8 -> 1.88x faster!)
GD_OS void run_h1() {
    WAYPOINT("GH10");
    const uint32_t ctx = cbase(CB_WORK);
    const uint32_t ngen = me.num_steps * N_BLOCKS;
    for (uint32_t g = 0; g < ngen; ++g) {
        wait_ge(S_CTX_ARR, 64 * (g + 1));
        wait_ge(S_CTX_RDY, D_T * (g + 1));
        mcast_linked(me.rown, ctx, ctx, RT * H_T * T8, S_SRC0 + 0, S_CTX_FLAG, g + 1);
    }
    WAYPOINT("GH19");
}

// ------------------------------------------------------------------ H2 & H3: Parallel Zero-Overlap Linked FF Hubs!
// H2=(10,5)->noc(13,7) mcasts rown (y=2..7); H3=(10,9)->noc(13,11) mcasts r32b (y=8..11) — ZERO shared NOC_1 links!
// After H2's rown completes (write_barrier releases VC 4), H2 signals S_H2_DONE -> H3 runs linked r16 solo!
GD_OS void run_ff_hub(bool is_h3) {
    WAYPOINT("GH20");
    const uint32_t ffh = cbase(CB_FFH);
    const uint32_t ngen = me.num_steps * N_BLOCKS;
    for (uint32_t g = 0; g < ngen; ++g) {
        wait_ge(S_FFH_ARR, D_T * (g + 1));
        wait_ge(S_FFH_RDY, D_T * (g + 1));
        if (!is_h3) {
            mcast_linked(me.rown, ffh, ffh, FFH_CAP * T8, S_SRC0 + 0, S_FFH_FLAG, g + 1);
            noc_async_write_barrier();
            inc_at(me.h3x, me.h3y, S_H2_DONE);
        } else {
            mcast_linked(me.r32b, ffh, ffh, FFH_CAP * T8, S_SRC0 + 0, S_FFH_FLAG, g + 1);
            wait_ge(S_H2_DONE, g + 1);
            mcast_linked(me.r16, ffh, ffh, FFH_CAP * T8, S_SRC0 + 1, S_FFH_FLAG, g + 1);
        }
    }
    WAYPOINT("GH29");
}

// ------------------------------------------------------------------ H4: StateEnc Relay + ActionDec L2 + Euler Hub
GD_OS void run_h4() {
    WAYPOINT("GH40");
    const uint32_t work = cbase(CB_CTX);
    const uint32_t xt = cbase(CB_XT);
    // 1. Boot StateEncoder h_s [32] relay -> R_OWN CB_CTX[0..31]
    wait_ge(S_SE_ARR, OUT_T);
    wait_ge(S_SE_RDY, D_T);
    mcast_linked(me.rown, work, work, OUT_T * T16, S_SRC0 + 0, S_SE_FLAG, 1);

    // 2. Denoising steps
    uint32_t dec_arr = 0;
    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // Multicast bf16 x_t [2, 5] -> R_OWN
        WAYPOINT("GH41");
        cb_wait_front(CB_XT, RT * ACT_T);
        wait_ge(S_XT_RDY, D_T * (s + 1));
        mcast_linked(me.rown, xt, xt, RT * ACT_T * T16, S_SRC0 + 1, S_XT_FLAG, s + 1);
        cb_pop_front(CB_XT, RT * ACT_T);

        // Gather proj_out_2 y [2, 32] -> mcast to R_DEC (0..31) for ActionDec W1
        WAYPOINT("GH42");
        dec_arr += OUT_T;
        wait_ge(S_DEC_ARR, dec_arr);
        wait_ge(S_DEC_RDY, OUT_T * (s + 1));
        mcast_linked(me.rdec, work, work, RT * OUT_T * T16, S_SRC0 + 2, S_DEC_FLAG, s + 1);

        // Gather ActionDec W1 d1 [2, 32] -> hand CB_CTX to H4 TRISC for ActionDec W2 + Euler!
        WAYPOINT("GH43");
        dec_arr += OUT_T;
        cb_reserve_back(CB_CTX, CTX_CAP);
        wait_ge(S_DEC_ARR, dec_arr);
        cb_push_back(CB_CTX, CTX_CAP);
    }

    // Write final denoised fp32 action_pred [64, 160] -> DRAM C_OUT!
    WAYPOINT("GH44");
    cb_wait_front(CB_OUT32, RT * ACT_T);
    const uint32_t src = get_read_ptr(CB_OUT32);
    for (uint32_t i = 0; i < RT * ACT_T; ++i) {
        wrp(C_OUT, T32, i, src + i * T32);
    }
    noc_async_write_barrier();
    cb_pop_front(CB_OUT32, RT * ACT_T);
    WAYPOINT("GH49");
}

// ------------------------------------------------------------------ Worker helpers
FORCE_INLINE void worker_recv_in0(uint32_t rdy_w, uint32_t flag_w, uint32_t& gen) {
    ++gen;
    cb_reserve_back(CB_IN0, IN0_CAP);
    inc_at(me.h0x, me.h0y, rdy_w);
    wait_ge(flag_w, gen);
    cb_push_back(CB_IN0, IN0_CAP);
}

FORCE_INLINE void owner_ship_in0() {
    cb_wait_front(CB_FO, FO_CAP);
    write_to(get_read_ptr(CB_FO), me.h0x, me.h0y, cbase(CB_IN0) + me.wid * RT * T8, RT * T8);
    noc_async_write_barrier();
    inc_at(me.h0x, me.h0y, S_IN0_ARR);
    cb_pop_front(CB_FO, FO_CAP);
}

FORCE_INLINE void owner_ln_exchange(uint32_t& mu_g) {
    ++mu_g;
    cb_wait_front(CB_STO, 1);
    cb_reserve_back(CB_MU, 4);
    write_to(get_read_ptr(CB_STO), me.h0x, me.h0y, cbase(CB_STAT) + me.wid * T32, T32);
    noc_async_write_barrier();
    inc_at(me.h0x, me.h0y, S_STAT_ARR);
    cb_pop_front(CB_STO, 1);

    inc_at(me.h0x, me.h0y, S_MU_RDY);
    wait_ge(S_MU_FLAG, mu_g);
    cb_push_back(CB_MU, 4);

    owner_ship_in0();
}

// ------------------------------------------------------------------ Compute Workers (id 0..95)
GD_OS void run_worker() {
    const bool is_own = me.has(R_OWN);
    const bool is_dec = me.has(R_DEC);
    const bool is_attn = me.has(R_ATTN);
    const bool is_k1 = me.has(R_K1);
    const uint32_t wid = me.wid;

    // 1. Boot StateEncoder (Owners 0..47)
    WAYPOINT("GW00");
    if (is_own) {
        if (is_dec) {
            cb_wait_front(CB_OUT, OUT_CAP);
            write_to(get_read_ptr(CB_OUT), me.h4x, me.h4y, cbase(CB_CTX) + wid * T16, T16);
            noc_async_write_barrier();
            inc_at(me.h4x, me.h4y, S_SE_ARR);
            cb_pop_front(CB_OUT, OUT_CAP);
        }
        inc_at(me.h4x, me.h4y, S_SE_RDY);
        wait_ge(S_SE_FLAG, 1);
        // Signal TRISC that h_s[0..31] landed in CB_CTX[0..31] via CB_AQ token!
        cb_reserve_back(CB_AQ, 2);
        cb_push_back(CB_AQ, 2);
    }

    uint32_t mu_g = 0, g_own = 0, g_64 = 0, g_96 = 0, g_dec = 0;
    uint32_t ctx_g = 0, ff_g = 0, kv_g = 0, q_arr_acc = 0, kv_arr_acc = 0, part_g = 0;
#ifdef GD_PROF
    uint32_t prof[10] = {0};
    const bool is_p = (wid == 0);
#endif

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // ---- ActionEncoder (Owners 0..47)
        WAYPOINT("GW01");
#ifdef GD_PROF
        uint32_t ts0 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        if (is_own) {
            cb_reserve_back(CB_XT, RT * ACT_T);
            inc_at(me.h4x, me.h4y, S_XT_RDY);
            wait_ge(S_XT_FLAG, s + 1);
            cb_push_back(CB_XT, RT * ACT_T);
            owner_ship_in0();                                 // a
            worker_recv_in0(S_RDY_OWN, S_FLAG_OWN, g_own);    // recv a
            owner_ship_in0();                                 // h
            worker_recv_in0(S_RDY_OWN, S_FLAG_OWN, g_own);    // recv h
        }
#ifdef GD_PROF
        if (is_p) prof[0] += reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - ts0;  // ActionEnc
#endif

        // ---- 32 AlternateVLDiT blocks
        uint32_t img_bi = 0, txt_bi = 0;
        for (uint32_t l = 0; l < N_BLOCKS; ++l) {
            const bool is_even = (l & 1u) == 0u;
            const bool is_txt = (l & 3u) == 0u;

            // 1. norm1 + QKV input
            WAYPOINT("GW02");
#ifdef GD_PROF
            uint32_t t0 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
            if (is_own) {
                owner_ln_exchange(mu_g);
            }
            if (is_even) {
                if (is_attn) {
                    worker_recv_in0(S_RDY_64, S_FLAG_64, g_64);
                }
            } else {
                worker_recv_in0(S_RDY_96, S_FLAG_96, g_96);
            }
#ifdef GD_PROF
            uint32_t t1 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif

            // 2. Q/K/V projection + peer exchange + Attention!
            WAYPOINT("GW03");
            if (is_even) {
                if (is_attn) {
                    // Ship Q[r=0] to core h=wid/2, Q[r=1] to core 32+wid/2 (slot d = wid&1!)
                    cb_wait_front(CB_OUT, OUT_CAP);
                    const uint32_t sptr = get_read_ptr(CB_OUT);
                    const uint32_t d_off = (wid & 1u) * T16;
                    write_to(sptr + 0 * T16, me.q0x, me.q0y, cbase(CB_AQ) + d_off, T16);
                    write_to(sptr + 1 * T16, me.q1x, me.q1y, cbase(CB_AQ) + d_off, T16);
                    noc_async_write_barrier();
                    inc_at(me.q0x, me.q0y, S_Q_ARR);
                    inc_at(me.q1x, me.q1y, S_Q_ARR);
                    cb_pop_front(CB_OUT, OUT_CAP);

                    // Wait for both Q tiles (d=0,1)
                    WAYPOINT("GW04");
                    cb_reserve_back(CB_AQ, 2);
                    q_arr_acc += 2;
                    wait_ge(S_Q_ARR, q_arr_acc);
                    cb_push_back(CB_AQ, 2);

                    // Load bfp8 Cross K/V into CB_WORK[0..55] (1.88x faster DRAM read & peer unicast!)
                    WAYPOINT("GW05");
                    cb_reserve_back(CB_WORK, WORK_CAP);
                    const uint32_t akv = get_write_ptr(CB_WORK);
                    const uint32_t h = wid & 31u;
                    if (is_txt) {
                        const uint32_t base_pg = txt_bi * KV_TXT_BLK_T + h * KV_TXT_HEAD_T;
                        for (uint32_t i = 0; i < 4; ++i) {
                            rdp(C_KV_TXT, T8, base_pg + i, akv + (AKV_KK + i) * T8);
                            rdp(C_KV_TXT, T8, base_pg + 4 + i, akv + (AKV_VV + i) * T8);
                        }
                        noc_async_read_barrier();
                    } else {
                        ++kv_g;
                        if (wid < NHEAD) {
                            const uint32_t base_pg = img_bi * KV_IMG_BLK_T + h * KV_IMG_HEAD_T;
                            for (uint32_t i = 0; i < KV_IMG_HALF; ++i) {
                                rdp(C_KV_IMG, T8, base_pg + i, akv + (AKV_KK + i) * T8);
                                rdp(C_KV_IMG, T8, base_pg + KV_IMG_HALF + i, akv + (AKV_VV + i) * T8);
                            }
                            noc_async_read_barrier();
                            wait_ge(S_KV_RDY, kv_g);
                            write_to(akv, me.ktx, me.kty, akv, KV_IMG_HEAD_T * T8);
                            noc_async_write_barrier();
                            inc_at(me.ktx, me.kty, S_KV_ARR);
                        } else {
                            inc_at(me.ktx, me.kty, S_KV_RDY);
                            ++kv_arr_acc;
                            wait_ge(S_KV_ARR, kv_arr_acc);
                        }
                    }
                    cb_push_back(CB_WORK, WORK_CAP);

                    // Ship bfp8 attention ctx[2 tiles] -> H1 CB_WORK[(qrow*64 + h*2)*T8]!
                    WAYPOINT("GW06");
                    cb_wait_front(CB_FO, FO_CAP);
                    const uint32_t qrow = (wid >= NHEAD) ? 1u : 0u;
                    write_to(get_read_ptr(CB_FO), me.h1x, me.h1y,
                             cbase(CB_WORK) + (qrow * H_T + h * HD_T) * T8, HD_T * T8);
                    noc_async_write_barrier();
                    inc_at(me.h1x, me.h1y, S_CTX_ARR);
                    cb_pop_front(CB_FO, FO_CAP);
                }
                if (is_txt) {
                    ++txt_bi;
                } else {
                    ++img_bi;
                }
            } else {
                // Odd block: 0..31 -> bf16 Q[h, r, d] (CB_OUT); 32..63 -> bfp8 K[h, d, r] (CB_FO); 64..95 -> bfp8 V[h, r, d] (CB_FO)!
                WAYPOINT("GW07");
                if (wid < 32) {
                    cb_wait_front(CB_OUT, OUT_CAP);
                    const uint32_t sptr = get_read_ptr(CB_OUT);
                    write_to(sptr + 0 * T16, me.myx, me.myy, cbase(CB_AQ), 2 * T16);
                    write_to(sptr + 2 * T16, me.ktx, me.kty, cbase(CB_AQ), 2 * T16);
                    noc_async_write_barrier();
                    inc_at(me.myx, me.myy, S_Q_ARR);
                    inc_at(me.ktx, me.kty, S_Q_ARR);
                    cb_pop_front(CB_OUT, OUT_CAP);
                } else if (wid < 64) {
                    cb_wait_front(CB_FO, FO_CAP);
                    const uint32_t sptr = get_read_ptr(CB_FO);
                    const uint32_t dst = cbase(CB_WORK) + AKV_KK * T8;
                    write_to(sptr, me.ktx, me.kty, dst, 4 * T8);
                    write_to(sptr, me.myx, me.myy, dst, 4 * T8);
                    noc_async_write_barrier();
                    inc_at(me.ktx, me.kty, S_KV_ARR);
                    inc_at(me.myx, me.myy, S_KV_ARR);
                    cb_pop_front(CB_FO, FO_CAP);
                } else {
                    cb_wait_front(CB_FO, FO_CAP);
                    const uint32_t sptr = get_read_ptr(CB_FO);
                    const uint32_t dst = cbase(CB_WORK) + AKV_VV * T8;
                    write_to(sptr, me.q0x, me.q0y, dst, 4 * T8);
                    write_to(sptr, me.q1x, me.q1y, dst, 4 * T8);
                    noc_async_write_barrier();
                    inc_at(me.q0x, me.q0y, S_KV_ARR);
                    inc_at(me.q1x, me.q1y, S_KV_ARR);
                    cb_pop_front(CB_FO, FO_CAP);
                }

                if (is_attn) {
                    WAYPOINT("GW08");
                    cb_reserve_back(CB_AQ, 2);
                    q_arr_acc += 1;
                    wait_ge(S_Q_ARR, q_arr_acc);
                    cb_push_back(CB_AQ, 2);

                    cb_reserve_back(CB_WORK, WORK_CAP);
                    kv_arr_acc += 2;
                    wait_ge(S_KV_ARR, kv_arr_acc);
                    cb_push_back(CB_WORK, WORK_CAP);

                    cb_wait_front(CB_FO, FO_CAP);
                    const uint32_t h = wid & 31u;
                    const uint32_t qrow = (wid >= NHEAD) ? 1u : 0u;
                    write_to(get_read_ptr(CB_FO), me.h1x, me.h1y,
                             cbase(CB_WORK) + (qrow * H_T + h * HD_T) * T8, HD_T * T8);
                    noc_async_write_barrier();
                    inc_at(me.h1x, me.h1y, S_CTX_ARR);
                    cb_pop_front(CB_FO, FO_CAP);
                }
            }

            // 3. to_out (Owners 0..47, bfp8 CB_WORK!) + norm3 -> R_96
            WAYPOINT("GW09");
#ifdef GD_PROF
            uint32_t t2 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
            if (is_own) {
                ++ctx_g;
                cb_reserve_back(CB_WORK, WORK_CAP);
                inc_at(me.h1x, me.h1y, S_CTX_RDY);
                wait_ge(S_CTX_FLAG, ctx_g);
                cb_push_back(CB_WORK, WORK_CAP);
                owner_ln_exchange(mu_g);
            }
            worker_recv_in0(S_RDY_96, S_FLAG_96, g_96);
#ifdef GD_PROF
            uint32_t t3 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif

            // 4. FF1 (all 96 Workers -> parallel H2 [0..47] & H3 [48..95]) + FF2 (K-split=2!)
            WAYPOINT("GW10");
            ++ff_g;
            cb_wait_front(CB_FO, FO_CAP);
            const uint32_t fh_x = is_k1 ? me.h3x : me.h2x;
            const uint32_t fh_y = is_k1 ? me.h3y : me.h2y;
            const uint32_t slot = is_k1 ? (wid - 48) : wid;
            write_to(get_read_ptr(CB_FO), fh_x, fh_y, cbase(CB_FFH) + slot * FO_CAP * T8, FO_CAP * T8);
            noc_async_write_barrier();
            inc_at(fh_x, fh_y, S_FFH_ARR);
            cb_pop_front(CB_FO, FO_CAP);

            WAYPOINT("GW11");
            cb_reserve_back(CB_FFH, WORK_CAP);
            inc_at(fh_x, fh_y, S_FFH_RDY);
            wait_ge(S_FFH_FLAG, ff_g);
            cb_push_back(CB_FFH, WORK_CAP);
#ifdef GD_PROF
            uint32_t t4 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif

            WAYPOINT("GW12");
            ++part_g;
            if (is_k1) {
                cb_wait_front(CB_OUT32, RT);
                wait_ge(S_PART_RDY, part_g);
                write_to(get_read_ptr(CB_OUT32), me.pairx, me.pairy, cbase(CB_PART), RT * T32);
                noc_async_write_barrier();
                inc_at(me.pairx, me.pairy, S_PART_ARR);
                cb_pop_front(CB_OUT32, RT);
            } else {
                cb_reserve_back(CB_PART, RT);
                inc_at(me.pairx, me.pairy, S_PART_RDY);
                wait_ge(S_PART_ARR, part_g);
                cb_push_back(CB_PART, RT);
            }
#ifdef GD_PROF
            uint32_t t5 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
            if (is_p) {
                prof[1] += t1 - t0;  // norm1
                if (is_even) prof[2] += t2 - t1; else prof[3] += t2 - t1;  // even vs odd QKV+Attn
                prof[4] += t3 - t2;  // to_out + norm3
                prof[5] += t4 - t3;  // FF1 + H2/H3 mcast
                prof[6] += t5 - t4;  // FF2 + part
            }
#endif
        }

        // ---- DiTOutputHead + ActionDecoder W1 (Owners 0..31!)
        WAYPOINT("GW13");
#ifdef GD_PROF
        uint32_t te0 = is_p ? reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) : 0;
#endif
        if (is_own) {
            owner_ln_exchange(mu_g);
        }
        if (is_dec) {
            worker_recv_in0(S_RDY_DEC, S_FLAG_DEC, g_dec);
            // Ship proj_out_2 y[2, 1] -> H4 CB_CTX[wid * RT * T16]
            cb_wait_front(CB_OUT, OUT_CAP);
            write_to(get_read_ptr(CB_OUT), me.h4x, me.h4y, cbase(CB_CTX) + wid * RT * T16, RT * T16);
            noc_async_write_barrier();
            inc_at(me.h4x, me.h4y, S_DEC_ARR);
            cb_pop_front(CB_OUT, OUT_CAP);

            // Recv full y[2, 32] from H4 -> ActionDec W1 -> ship d1[2, 1] -> H4!
            cb_reserve_back(CB_CTX, CTX_CAP);
            inc_at(me.h4x, me.h4y, S_DEC_RDY);
            wait_ge(S_DEC_FLAG, s + 1);
            cb_push_back(CB_CTX, CTX_CAP);

            cb_wait_front(CB_OUT, OUT_CAP);
            write_to(get_read_ptr(CB_OUT), me.h4x, me.h4y, cbase(CB_CTX) + wid * RT * T16, RT * T16);
            noc_async_write_barrier();
            inc_at(me.h4x, me.h4y, S_DEC_ARR);
            cb_pop_front(CB_OUT, OUT_CAP);
        }
#ifdef GD_PROF
        if (is_p) prof[7] += reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - te0;  // OutHead+Dec
#endif
    }
#ifdef GD_PROF
    if (is_p) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
        for (uint32_t i = 0; i < 8; ++i) p[i] = prof[i];
        asm volatile("fence" ::: "memory");
        noc_async_write(cbase(CB_SYNC), bdram(C_CTRL, CTRL_BYTES).get_noc_addr(0, 32), 32);
        noc_async_write_barrier();
    }
#endif
    WAYPOINT("GW99");
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    load_args();
    boot_and_prologue();
    if (me.has(R_H0)) {
        run_h0();
    } else if (me.has(R_H1)) {
        run_h1();
    } else if (me.has(R_H2)) {
        run_ff_hub(false);
    } else if (me.has(R_H3)) {
        run_ff_hub(true);
    } else if (me.has(R_H4)) {
        run_h4();
    } else if (me.has(R_WORK)) {
        run_worker();
    }
    noc_async_full_barrier();
}
