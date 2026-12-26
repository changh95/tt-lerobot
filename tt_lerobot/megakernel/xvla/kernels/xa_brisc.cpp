// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (XVLA_ACTION_LOOP) BRISC (NoC 1): zero-global-barrier continuous dataflow engine!
//   - H0: Euler x_t mcast, x_hat gather/mcast to R_QKV (48) & R_MLP (64), final action_decoder writeback
//   - H1: ctx gather from R_Q0+R_Q1 (32) -> mcast to R_OWN (32)
//   - R_PHUB (4 cores) + H_STAT (1 core): 4-way parallel tree LayerNorm stats reduce + [mu, rstd] mcast
//   - R_MLP (64 cores, overlapping R_OWN / R_Q0 / R_K / R_V / R_Q1): QKV + 2-way Attn + O_proj + MLP
#include "api/dataflow/dataflow_api.h"
#include "xa_defs.hpp"

using namespace xvla;
using namespace xa;

namespace {

constexpr uint32_t MT = get_compile_time_arg_val(CT_MT);
constexpr uint32_t R0 = get_compile_time_arg_val(CT_R0);
constexpr uint32_t R1 = MT - R0;
constexpr uint32_t Q0_R = (MT + 3) / 4;
constexpr uint32_t K_R  = (MT + 2) / 4;
constexpr uint32_t V_R  = (MT + 1) / 4;
constexpr uint32_t Q1_R = MT / 4;
constexpr uint32_t K_OFF  = Q0_R;
constexpr uint32_t V_OFF  = Q0_R + K_R;
constexpr uint32_t Q1_OFF = Q0_R + K_R + V_R;
constexpr uint32_t IN0_PAGES = MT * D_T;

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
XVLA_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, bdram(arg, z), l1);
}
XVLA_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
FORCE_INLINE void inc_at(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, s_addr(w)), n);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {}
}
FORCE_INLINE void write_to(uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t bytes) {
    noc_async_write(src, get_noc_addr(x, y, dst), bytes);
}

struct Rect {
    uint32_t x0, y0, x1, y1, n;
};

// Zero-overlap linked multicast (all concurrent rects in Stage 3 are strictly disjoint -> 300+ GB/s like smolvla!)
XVLA_NOINL void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flag_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n);
    noc_async_writes_flushed();
}

struct Me {
    uint32_t role, x, y, myx, myy, head, own_n, kg, ng;
    uint32_t q0x, q0y, q1x, q1y, kx, ky, vx, vy, phx, phy, rlx, rly;
    uint32_t ox[4], oy[4];
    uint32_t h0x, h0y, h1x, h1y, hsx, hsy;
    Rect row, rqkv, rmlp, rown, rall;
    uint32_t num_steps, arena;
    bool has(uint32_t b) const { return (role & b) != 0; }
};
Me me;

XVLA_OS void load_args() {
    me.role  = rta(A_ROLE);
    me.x     = rta(A_X);
    me.y     = rta(A_Y);
    me.myx   = rta(A_MYX);
    me.myy   = rta(A_MYY);
    me.head  = rta(A_HEAD);
    me.own_n = rta(A_OWN_N);
    me.kg    = rta(A_KG);
    me.ng    = rta(A_NG);
    me.q0x   = rta(A_Q0_X);  me.q0y = rta(A_Q0_Y);
    me.q1x   = rta(A_Q1_X);  me.q1y = rta(A_Q1_Y);
    me.kx    = rta(A_K_X);   me.ky  = rta(A_K_Y);
    me.vx    = rta(A_V_X);   me.vy  = rta(A_V_Y);
    me.phx   = rta(A_PHUB_X); me.phy = rta(A_PHUB_Y);
    me.rlx   = rta(A_ROWL_X); me.rly = rta(A_ROWL_Y);
    me.row   = {rta(A_ROW_X0), rta(A_ROW_X0 + 1), rta(A_ROW_X0 + 2), rta(A_ROW_X0 + 3), 7};
    for (uint32_t i = 0; i < 4; ++i) {
        me.ox[i] = rta(A_OWNX0 + i);
        me.oy[i] = rta(A_OWNY0 + i);
    }
    me.h0x  = cra(C_H0_X);  me.h0y = cra(C_H0_Y);
    me.h1x  = cra(C_H1_X);  me.h1y = cra(C_H1_Y);
    me.hsx  = cra(C_HS_X);  me.hsy = cra(C_HS_Y);
    me.rqkv = {cra(C_RQKV_X0), cra(C_RQKV_X0 + 1), cra(C_RQKV_X0 + 2), cra(C_RQKV_X0 + 3), 48};
    me.rmlp = {cra(C_RMLP_X0), cra(C_RMLP_X0 + 1), cra(C_RMLP_X0 + 2), cra(C_RMLP_X0 + 3), 64};
    me.rown = {cra(C_ROWN_X0), cra(C_ROWN_X0 + 1), cra(C_ROWN_X0 + 2), cra(C_ROWN_X0 + 3), 32};
    me.rall = {cra(C_RALL_X0), cra(C_RALL_X0 + 1), cra(C_RALL_X0 + 2), cra(C_RALL_X0 + 3), NCORES - 1};
    me.arena = cbase(CB_ARENA);
}

XVLA_OS void boot_and_prologue() {
    for (uint32_t w = 0; w < S_WORDS; ++w) *s_ptr(w) = 0;
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    const uint32_t ctrl_l1 = cbase(CB_CTRL);
    cb_reserve_back(CB_CTRL, 1);
    if (me.has(R_H0)) {
        rdp(C_CTRL, CTRL_BYTES, 0, ctrl_l1);
        noc_async_read_barrier();
    }
    noc_semaphore_inc(get_noc_addr(me.h0x, me.h0y, sem_arr), 1);
    if (me.has(R_H0)) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        noc_async_write_multicast(
            ctrl_l1, mcast_addr(me.rall.x0, me.rall.y0, me.rall.x1, me.rall.y1, ctrl_l1), CTRL_BYTES, me.rall.n, false);
        noc_async_write_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(
            sem_go, mcast_addr(me.rall.x0, me.rall.y0, me.rall.x1, me.rall.y1, sem_go), me.rall.n, false);
        noc_async_write_barrier();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    me.num_steps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_l1)[0];
    cb_push_back(CB_CTRL, 1);

    const bool computes = me.has(R_MLP | R_OWN | R_PHUB | R_HSTAT | R_H0);
    if (computes) {
        cb_reserve_back(CB_CONST, N_CONST);
        const uint32_t a = get_write_ptr(CB_CONST);
        for (uint32_t i = 0; i < N_CONST; ++i) rdp(C_CONST, T16, i, a + i * T16);
        noc_async_read_barrier();
        cb_push_back(CB_CONST, N_CONST);
    }

    if (me.has(R_MLP)) {
        cb_reserve_back(CB_MSK, MT);
        const uint32_t a = get_write_ptr(CB_MSK);
        for (uint32_t t = 0; t < MT; ++t) rdp(C_MSK, T16, t, a + t * T16);
        noc_async_read_barrier();
        cb_push_back(CB_MSK, MT);
    }

    if (me.has(R_OWN)) {
        // Permanent L1 context CB_XCTX[0..MT-2] (loaded ONCE across all N steps!)
        cb_reserve_back(CB_XCTX, MT - 1);
        const uint32_t ac = get_write_ptr(CB_XCTX);
        for (uint32_t r = 0; r < MT - 1; ++r) {
            rdp(C_XCTX, T16, r * D_T + me.own_n, ac + r * T16);
        }
        // Resident boot table: [W_act(0), W_prop(1), pos0(2), step_bias[0..15](3..18), proprio(19)]
        // Reserve/push all 33 pages of CB_BOOT so rd_ptr/wr_ptr wrap cleanly across trace replays!
        cb_reserve_back(CB_BOOT, 33);
        const uint32_t ab = get_write_ptr(CB_BOOT);
        rdp(C_WACT, T16, me.own_n, ab + 0 * T16);
        rdp(C_WPROP, T16, me.own_n, ab + 1 * T16);
        rdp(C_POS0, T16, me.own_n, ab + 2 * T16);
        for (uint32_t s = 0; s < me.num_steps; ++s) {
            rdp(C_SBIAS, T16, s * D_T + me.own_n, ab + (3 + s) * T16);
        }
        rdp(C_PROPRIO, T16, 0, ab + 19 * T16);
        noc_async_read_barrier();
        cb_push_back(CB_XCTX, MT - 1);
        cb_push_back(CB_BOOT, 33);
    }

    if (me.has(R_H0)) {
        cb_reserve_back(CB_BOOT, 33);
        const uint32_t ab = get_write_ptr(CB_BOOT);
        for (uint32_t k = 0; k < D_T; ++k) rdp(C_WDEC, T16, k, ab + k * T16);
        rdp(C_BDEC, T16, 0, ab + D_T * T16);
        cb_reserve_back(CB_NOISE, 1);
        rdp(C_NOISE, T32, 0, get_write_ptr(CB_NOISE));
        noc_async_read_barrier();
        cb_push_back(CB_BOOT, 33);
        cb_push_back(CB_NOISE, 1);
    }
}

XVLA_OS void run_h0() {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t xt_dst = cbase(CB_XT);
    cb_point(CB_ACT16, in0, D_T, T16);
    uint32_t x_arr_tgt = 0, x_rdy_tgt = 0, x_gen = 0;

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // 1. Broadcast x_t (1 bf16 tile) to all 32 Owners!
        cb_wait_front(CB_XT, 1);
        wait_ge(S_XT_RDY, D_T * (s + 1));
        mcast_round(me.rown, get_read_ptr(CB_XT), xt_dst, T16, S_SRC0 + 0, S_XT_FLAG, s + 1);
        cb_pop_front(CB_XT, 1);

        // 2. 24 blocks x (QKV x_hat mcast + MLP x_hat mcast)
#ifdef XA_PROF
        volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(me.arena + 200000);
        uint32_t pi = 0;
        auto stamp = [&](uint32_t step, uint32_t lay) {
            if (step == 0 && lay == 1 && pi < 16) prof[pi++] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        };
#endif
        for (uint32_t l = 0; l < N_L; ++l) {
#ifdef XA_PROF
            stamp(s, l);
#endif
            // LN1 -> QKV (48 cores)
            x_arr_tgt += D_T;
            wait_ge(S_X_ARR, x_arr_tgt);
#ifdef XA_PROF
            stamp(s, l);
#endif
            x_rdy_tgt += 48;
            wait_ge(S_X_RDY, x_rdy_tgt);
#ifdef XA_PROF
            stamp(s, l);
#endif
            ++x_gen;
            mcast_round(me.rqkv, in0, in0, IN0_PAGES * T8, S_SRC0 + 1, S_X_FLAG, x_gen);
#ifdef XA_PROF
            stamp(s, l);
#endif

            // LN2 -> MLP (64 cores)
            x_arr_tgt += D_T;
            wait_ge(S_X_ARR, x_arr_tgt);
#ifdef XA_PROF
            stamp(s, l);
#endif
            x_rdy_tgt += 64;
            wait_ge(S_X_RDY, x_rdy_tgt);
#ifdef XA_PROF
            stamp(s, l);
#endif
            ++x_gen;
            mcast_round(me.rmlp, in0, in0, IN0_PAGES * T8, S_SRC0 + 2, S_X_FLAG, x_gen);
#ifdef XA_PROF
            stamp(s, l);
#endif
        }

        // 3. Final row-0 LN -> action_decoder -> update Euler action!
        cb_reserve_back(CB_ACT16, D_T);
        wait_ge(S_ACT_ARR, D_T * (s + 1));
        cb_push_back(CB_ACT16, D_T);
    }

    // Write final action [32, 32] fp32 tile to DRAM via strict 1P/1C CB_STO (TRISC->BRISC)!
    cb_point(CB_STO, me.arena + LN_STO_OFF, 1, T32);
    cb_wait_front(CB_STO, 1);
#ifdef XA_PROF
    wrp(C_OUT, T32, 0, me.arena + 200000);
#else
    wrp(C_OUT, T32, 0, get_read_ptr(CB_STO));
#endif
    noc_async_write_barrier();
    cb_pop_front(CB_STO, 1);
}

XVLA_OS void run_h1() {
    const uint32_t ctx8 = cbase(CB_IN0);  // CB_CTX8 aliased onto CB_IN0!
    const uint32_t ngen = me.num_steps * N_L;
    for (uint32_t g = 0; g < ngen; ++g) {
        wait_ge(S_CTX_ARR, 64 * (g + 1));  // 4-way parallel Attention across all 64 cores!
        wait_ge(S_CTX_RDY, D_T * (g + 1));
        mcast_round(me.rown, ctx8, ctx8, IN0_PAGES * T8, S_SRC0 + 0, S_CTX_FLAG, g + 1);
    }
}

XVLA_OS void run_phub() {
    // R_PHUB never uses CB_IN0 -> place [nr, 8] fp32 CB_SUM inside CB_IN0 for single ROW_MOP reduction!
    const uint32_t sum_a = cbase(CB_IN0);
    const uint32_t sto_a = me.arena + LN_STO_OFF;
    const uint32_t row_id = me.y;  // 0..3
    uint32_t arr_tgt = 0;
    for (uint32_t s = 0; s < me.num_steps; ++s) {
        for (uint32_t k = 0; k < 2 * N_L + 1; ++k) {
            const uint32_t nr = (k == 2 * N_L) ? 1u : MT;
            cb_point(CB_SUM, sum_a, 8 * nr, T32);
            cb_point(CB_STO, sto_a, nr, T32);
            cb_reserve_back(CB_SUM, 8 * nr);
            arr_tgt += 8;
            wait_ge(S_STO_ARR, arr_tgt);
            cb_push_back(CB_SUM, 8 * nr);

            cb_wait_front(CB_STO, nr);
            const uint32_t ls = get_read_ptr(CB_STO);
            // Write in [nr, 4] layout directly into H_STAT's CB_SUM for single ROW_MOP reduction!
            for (uint32_t r = 0; r < nr; ++r) {
                write_to(ls + r * T32, me.hsx, me.hsy, sum_a + (r * 4 + row_id) * T32, T32);
            }
            noc_async_write_barrier();
            inc_at(me.hsx, me.hsy, S_STO_ARR);
            cb_pop_front(CB_STO, nr);
        }
    }
}

XVLA_OS void run_hstat() {
    const uint32_t sum_a = cbase(CB_IN0);
    const uint32_t mr_a = cbase(CB_MR);
    uint32_t ln_gen = 0;
    for (uint32_t s = 0; s < me.num_steps; ++s) {
        for (uint32_t k = 0; k < 2 * N_L + 1; ++k) {
            const uint32_t nr = (k == 2 * N_L) ? 1u : MT;
            cb_point(CB_SUM, sum_a, 4 * nr, T32);
            cb_reserve_back(CB_SUM, 4 * nr);
            wait_ge(S_STO_ARR, 4 * (ln_gen + 1));
            cb_push_back(CB_SUM, 4 * nr);

            // Always consume 2*MT slots of CB_MR so rd_ptr/wr_ptr wrap cleanly to mr_a every LN!
            cb_wait_front(CB_MR, 2 * MT);
            ++ln_gen;
            mcast_round(me.rown, mr_a, mr_a, 2 * nr * T32, S_SRC0 + 0, S_MR_FLAG, ln_gen);
            cb_pop_front(CB_MR, 2 * MT);
        }
    }
}

XVLA_OS void owner_ln_exchange(uint32_t nr, uint32_t& ln_gen, bool final_bf16) {
    // 1. Send packed partial stats [nr] fp32 tiles -> R_PHUB(y) CB_IN0 in [nr, 8] layout for ROW_MOP!
    cb_point(CB_STO, me.arena + OWN_STO_OFF, nr, T32);
    cb_wait_front(CB_STO, nr);
    const uint32_t lsto = get_read_ptr(CB_STO);
    const uint32_t pin0 = cbase(CB_IN0);
    for (uint32_t r = 0; r < nr; ++r) {
        write_to(lsto + r * T32, me.phx, me.phy, pin0 + (r * 8 + me.x) * T32, T32);
    }
    noc_async_write_barrier();
    inc_at(me.phx, me.phy, S_STO_ARR);
    cb_pop_front(CB_STO, nr);

    // 2. Receive [mu(nr), rstd(nr)] from H_STAT (always reserve/push 2*MT so CB_MR stays aligned at mr_a!)
    cb_reserve_back(CB_MR, 2 * MT);
    ++ln_gen;
    wait_ge(S_MR_FLAG, ln_gen);
    cb_push_back(CB_MR, 2 * MT);

    // 3. Send normalized x_hat -> H0!
    if (final_bf16) {
        // Strict 1P/1C TRISC->BRISC bf16 CB_Q1O!
        cb_point(CB_Q1O, me.arena + OWN_XS_OFF, 1, T16);
        cb_wait_front(CB_Q1O, 1);
        write_to(get_read_ptr(CB_Q1O), me.h0x, me.h0y, cbase(CB_IN0) + me.own_n * T16, T16);
        noc_async_write_barrier();
        inc_at(me.h0x, me.h0y, S_ACT_ARR);
        cb_pop_front(CB_Q1O, 1);
    } else {
        cb_point(CB_XS, me.arena + OWN_XS_OFF, nr, T8);
        cb_wait_front(CB_XS, nr);
        const uint32_t lxs = get_read_ptr(CB_XS);
        const uint32_t in0 = cbase(CB_IN0);
        for (uint32_t r = 0; r < nr; ++r) {
            write_to(lxs + r * T8, me.h0x, me.h0y, in0 + (r * D_T + me.own_n) * T8, T8);
        }
        noc_async_write_barrier();
        inc_at(me.h0x, me.h0y, S_X_ARR);
        cb_pop_front(CB_XS, nr);
    }
}

XVLA_OS void run_mlp_core() {
    const uint32_t A = me.arena;
    const uint32_t in0 = cbase(CB_IN0);
    uint32_t ln_gen = 0, x_gen = 0, g = 0;

    // Initial 4-way KV/Q readiness signals (each of Q0, K, V receives 3 signals!)
    if (me.has(R_Q0)) {
        inc_at(me.kx, me.ky, S_KV_RDY);
        inc_at(me.vx, me.vy, S_KV_RDY);
    } else if (me.has(R_K)) {
        inc_at(me.q0x, me.q0y, S_KV_RDY);
        inc_at(me.vx, me.vy, S_KV_RDY);
    } else if (me.has(R_V)) {
        inc_at(me.q0x, me.q0y, S_KV_RDY);
        inc_at(me.kx, me.ky, S_KV_RDY);
    } else if (me.has(R_Q1)) {
        inc_at(me.q0x, me.q0y, S_KV_RDY);
        inc_at(me.kx, me.ky, S_KV_RDY);
        inc_at(me.vx, me.vy, S_KV_RDY);
    }

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // Step prologue: Owners receive x_t -> run action_encoder + copy XCTX -> LN1(layer 0)!
        if (me.has(R_OWN)) {
            cb_reserve_back(CB_XT, 1);
            inc_at(me.h0x, me.h0y, S_XT_RDY);
            wait_ge(S_XT_FLAG, s + 1);
            cb_push_back(CB_XT, 1);
        }

        for (uint32_t l = 0; l < N_L; ++l, ++g) {
            // --- 1. LN1 (on R_OWN) -> x_hat arrives on R_QKV (48 cores)
            if (me.has(R_OWN)) {
                owner_ln_exchange(MT, ln_gen, false);
            }
            ++x_gen;
            if (me.has(R_Q0 | R_K | R_V)) {
                cb_reserve_back(CB_IN0, IN0_PAGES);
                inc_at(me.h0x, me.h0y, S_X_RDY);
                wait_ge(S_X_FLAG, x_gen);
                cb_push_back(CB_IN0, IN0_PAGES);
            }

            // --- 2. QKV outputs -> 4-way parallel Attention across ALL 64 cores (R_Q0, R_K, R_V, R_Q1)!
            if (me.has(R_Q0)) {
                cb_point(CB_Q1O, A + AT_Q_OFF + Q0_R * HD_T * T16, (MT - Q0_R) * HD_T, T16);
                cb_point(CB_KV, A + AT_KV_OFF, 2 * MT * HD_T, T8);
                cb_point(CB_CTXO, A + AT_CTXO_OFF, Q0_R * HD_T, T8);
                cb_wait_front(CB_Q1O, (MT - Q0_R) * HD_T);
                wait_ge(S_KV_RDY, 3 * (g + 1));
                const uint32_t lq = get_read_ptr(CB_Q1O);
                write_to(lq,                                 me.kx,  me.ky,  A + AT_Q_OFF, K_R * HD_T * T16);
                write_to(lq + K_R * HD_T * T16,              me.vx,  me.vy,  A + AT_Q_OFF, V_R * HD_T * T16);
                write_to(lq + (K_R + V_R) * HD_T * T16,      me.q1x, me.q1y, A + AT_Q_OFF, Q1_R * HD_T * T16);
                noc_async_write_barrier();
                inc_at(me.kx,  me.ky,  S_Q1_FLAG);
                inc_at(me.vx,  me.vy,  S_Q1_FLAG);
                inc_at(me.q1x, me.q1y, S_Q1_FLAG);
                cb_pop_front(CB_Q1O, (MT - Q0_R) * HD_T);

                cb_reserve_back(CB_KV, 2 * MT * HD_T);
                wait_ge(S_K_FLAG, g + 1);
                wait_ge(S_V_FLAG, g + 1);
                cb_push_back(CB_KV, 2 * MT * HD_T);

                cb_wait_front(CB_CTXO, Q0_R * HD_T);
                const uint32_t lc = get_read_ptr(CB_CTXO);
                for (uint32_t r = 0; r < Q0_R; ++r) {
                    write_to(lc + r * HD_T * T8, me.h1x, me.h1y, in0 + (r * D_T + me.head * HD_T) * T8, HD_T * T8);
                }
                noc_async_write_barrier();
                inc_at(me.h1x, me.h1y, S_CTX_ARR);
                cb_pop_front(CB_CTXO, Q0_R * HD_T);
            } else if (me.has(R_K)) {
                cb_point(CB_XS, A + AT_KVS_OFF, MT * HD_T, T8);
                cb_point(CB_Q, A + AT_Q_OFF, K_R * HD_T, T16);
                cb_point(CB_KV, A + AT_KV_OFF, 2 * MT * HD_T, T8);
                cb_point(CB_CTXO, A + AT_CTXO_OFF, K_R * HD_T, T8);
                cb_wait_front(CB_XS, MT * HD_T);
                wait_ge(S_KV_RDY, 3 * (g + 1));
                const uint32_t lk = get_read_ptr(CB_XS);
                write_to(lk, me.q0x, me.q0y, A + AT_KV_OFF, MT * HD_T * T8);
                write_to(lk, me.myx, me.myy, A + AT_KV_OFF, MT * HD_T * T8);
                write_to(lk, me.vx,  me.vy,  A + AT_KV_OFF, MT * HD_T * T8);
                write_to(lk, me.q1x, me.q1y, A + AT_KV_OFF, MT * HD_T * T8);
                noc_async_write_barrier();
                inc_at(me.q0x, me.q0y, S_K_FLAG);
                inc_at(me.vx,  me.vy,  S_K_FLAG);
                inc_at(me.q1x, me.q1y, S_K_FLAG);
                cb_pop_front(CB_XS, MT * HD_T);

                cb_reserve_back(CB_Q, K_R * HD_T);
                wait_ge(S_Q1_FLAG, g + 1);
                cb_push_back(CB_Q, K_R * HD_T);
                cb_reserve_back(CB_KV, 2 * MT * HD_T);
                wait_ge(S_V_FLAG, g + 1);
                cb_push_back(CB_KV, 2 * MT * HD_T);

                cb_wait_front(CB_CTXO, K_R * HD_T);
                const uint32_t lc = get_read_ptr(CB_CTXO);
                for (uint32_t r = 0; r < K_R; ++r) {
                    write_to(lc + r * HD_T * T8, me.h1x, me.h1y, in0 + ((K_OFF + r) * D_T + me.head * HD_T) * T8, HD_T * T8);
                }
                noc_async_write_barrier();
                inc_at(me.h1x, me.h1y, S_CTX_ARR);
                cb_pop_front(CB_CTXO, K_R * HD_T);
            } else if (me.has(R_V)) {
                cb_point(CB_XS, A + AT_KVS_OFF, MT * HD_T, T8);
                cb_point(CB_Q, A + AT_Q_OFF, V_R * HD_T, T16);
                cb_point(CB_KV, A + AT_KV_OFF, 2 * MT * HD_T, T8);
                cb_point(CB_CTXO, A + AT_CTXO_OFF, V_R * HD_T, T8);
                cb_wait_front(CB_XS, MT * HD_T);
                wait_ge(S_KV_RDY, 3 * (g + 1));
                const uint32_t lv = get_read_ptr(CB_XS);
                const uint32_t vdst = A + AT_KV_OFF + MT * HD_T * T8;
                write_to(lv, me.q0x, me.q0y, vdst, MT * HD_T * T8);
                write_to(lv, me.kx,  me.ky,  vdst, MT * HD_T * T8);
                write_to(lv, me.myx, me.myy, vdst, MT * HD_T * T8);
                write_to(lv, me.q1x, me.q1y, vdst, MT * HD_T * T8);
                noc_async_write_barrier();
                inc_at(me.q0x, me.q0y, S_V_FLAG);
                inc_at(me.kx,  me.ky,  S_V_FLAG);
                inc_at(me.q1x, me.q1y, S_V_FLAG);
                cb_pop_front(CB_XS, MT * HD_T);

                cb_reserve_back(CB_Q, V_R * HD_T);
                wait_ge(S_Q1_FLAG, g + 1);
                cb_push_back(CB_Q, V_R * HD_T);
                cb_reserve_back(CB_KV, 2 * MT * HD_T);
                wait_ge(S_K_FLAG, g + 1);
                cb_push_back(CB_KV, 2 * MT * HD_T);

                cb_wait_front(CB_CTXO, V_R * HD_T);
                const uint32_t lc = get_read_ptr(CB_CTXO);
                for (uint32_t r = 0; r < V_R; ++r) {
                    write_to(lc + r * HD_T * T8, me.h1x, me.h1y, in0 + ((V_OFF + r) * D_T + me.head * HD_T) * T8, HD_T * T8);
                }
                noc_async_write_barrier();
                inc_at(me.h1x, me.h1y, S_CTX_ARR);
                cb_pop_front(CB_CTXO, V_R * HD_T);
            } else if (me.has(R_Q1)) {
                cb_point(CB_Q, A + AT_Q_OFF, Q1_R * HD_T, T16);
                cb_point(CB_KV, A + AT_KV_OFF, 2 * MT * HD_T, T8);
                cb_point(CB_CTXO, A + AT_CTXO_OFF, Q1_R * HD_T, T8);
                cb_reserve_back(CB_Q, Q1_R * HD_T);
                wait_ge(S_Q1_FLAG, g + 1);
                cb_push_back(CB_Q, Q1_R * HD_T);
                cb_reserve_back(CB_KV, 2 * MT * HD_T);
                wait_ge(S_K_FLAG, g + 1);
                wait_ge(S_V_FLAG, g + 1);
                cb_push_back(CB_KV, 2 * MT * HD_T);
                cb_wait_front(CB_CTXO, Q1_R * HD_T);
                const uint32_t lc = get_read_ptr(CB_CTXO);
                for (uint32_t r = 0; r < Q1_R; ++r) {
                    write_to(lc + r * HD_T * T8, me.h1x, me.h1y, in0 + ((Q1_OFF + r) * D_T + me.head * HD_T) * T8, HD_T * T8);
                }
                noc_async_write_barrier();
                inc_at(me.h1x, me.h1y, S_CTX_ARR);
                cb_pop_front(CB_CTXO, Q1_R * HD_T);
            }

            // --- 3. Owners receive CB_CTX8 (aliased onto CB_IN0!) -> O_proj + res -> LN2!
            if (me.has(R_OWN)) {
                cb_point(CB_CTX8, in0, IN0_PAGES, T8);
                cb_reserve_back(CB_CTX8, IN0_PAGES);
                inc_at(me.h1x, me.h1y, S_CTX_RDY);
                wait_ge(S_CTX_FLAG, g + 1);
                cb_push_back(CB_CTX8, IN0_PAGES);
                owner_ln_exchange(MT, ln_gen, false);
            }

            // --- 4. MLP FC1 + GELU -> Row-local 1D bfp8 H mcast -> FC2 -> Owner Reduce!
            ++x_gen;
            cb_reserve_back(CB_IN0, IN0_PAGES);
            inc_at(me.h0x, me.h0y, S_X_RDY);
            wait_ge(S_X_FLAG, x_gen);
            cb_push_back(CB_IN0, IN0_PAGES);

            cb_point(CB_H, A + ML_H_OFF, 2 * MT, T8);
            cb_point(CB_HG, A + ML_HG_OFF, 16 * MT, T8);
            cb_point(CB_DP, A + ML_DP_OFF, 4 * MT, T8);

            cb_wait_front(CB_H, 2 * MT);
            const uint32_t lh = get_read_ptr(CB_H);
            for (uint32_t r = 0; r < MT; ++r) {
                write_to(lh + r * 2 * T8, me.rlx, me.rly, A + ML_HG_OFF + (r * 16 + me.ng * 2) * T8, 2 * T8);
            }
            noc_async_write_barrier();
            inc_at(me.rlx, me.rly, S_H_ARR);
            cb_pop_front(CB_H, 2 * MT);

            if (me.has(R_ROWLEAD)) {
                wait_ge(S_H_ARR, 8 * (g + 1));
                wait_ge(S_H_RDY, 7 * (g + 1));
                cb_reserve_back(CB_HG, 16 * MT);
                mcast_round(me.row, A + ML_HG_OFF, A + ML_HG_OFF, 16 * MT * T8, S_SRC0 + 0, S_H_FLAG, g + 1);
                cb_push_back(CB_HG, 16 * MT);
            } else {
                cb_reserve_back(CB_HG, 16 * MT);
                inc_at(me.rlx, me.rly, S_H_RDY);
                wait_ge(S_H_FLAG, g + 1);
                cb_push_back(CB_HG, 16 * MT);
            }

            // Send 4 FC2 column partials (MT tiles each) to 4 Owners' CB_RED (non-overlapping in CB_ARENA!)
            cb_wait_front(CB_DP, 4 * MT);
            const uint32_t ldp = get_read_ptr(CB_DP);
            for (uint32_t i = 0; i < 4; ++i) {
                write_to(ldp + i * MT * T8, me.ox[i], me.oy[i], A + ML_RED_OFF + me.kg * MT * T8, MT * T8);
            }
            noc_async_write_barrier();
            for (uint32_t i = 0; i < 4; ++i) inc_at(me.ox[i], me.oy[i], S_RED_ARR);
            cb_pop_front(CB_DP, 4 * MT);

            // Owners reduce 8 partials into CB_XRES!
            if (me.has(R_OWN)) {
                cb_point(CB_RED, A + ML_RED_OFF, 8 * MT, T8);
                cb_reserve_back(CB_RED, 8 * MT);
                wait_ge(S_RED_ARR, 8 * (g + 1));
                cb_push_back(CB_RED, 8 * MT);
            }

            // Signal 4-way KV/Q readiness for next layer!
            if (g + 1 < me.num_steps * N_L) {
                if (me.has(R_Q0)) {
                    inc_at(me.kx, me.ky, S_KV_RDY);
                    inc_at(me.vx, me.vy, S_KV_RDY);
                } else if (me.has(R_K)) {
                    inc_at(me.q0x, me.q0y, S_KV_RDY);
                    inc_at(me.vx, me.vy, S_KV_RDY);
                } else if (me.has(R_V)) {
                    inc_at(me.q0x, me.q0y, S_KV_RDY);
                    inc_at(me.kx, me.ky, S_KV_RDY);
                } else if (me.has(R_Q1)) {
                    inc_at(me.q0x, me.q0y, S_KV_RDY);
                    inc_at(me.kx, me.ky, S_KV_RDY);
                    inc_at(me.vx, me.vy, S_KV_RDY);
                }
            }
        }

        // End of step: Owners run final row-0 LN -> send bf16 x_hat_row0 to H0!
        if (me.has(R_OWN)) {
            owner_ln_exchange(1, ln_gen, true);
        }
    }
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
    } else if (me.has(R_PHUB)) {
        run_phub();
    } else if (me.has(R_HSTAT)) {
        run_hstat();
    } else if (me.has(R_MLP)) {
        run_mlp_core();
    }
    noc_async_full_barrier();
}
