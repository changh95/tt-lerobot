// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (XVLA_PREFIX) BRISC (NoC 1): zero-barrier continuous dataflow for 12L Post-LN BART + vlm/aux proj!
//   - 100% unlinked (linked=false) multicasts + write barrier -> physically immune to NOC_1 VC deadlock!
#include "api/dataflow/dataflow_api.h"
#include "xp_defs.hpp"

using namespace xvla;
using namespace xp;

namespace {

constexpr uint32_t BT = get_compile_time_arg_val(CT_BT);
constexpr uint32_t TXT_T = get_compile_time_arg_val(CT_TXT_T);
constexpr uint32_t NAUX = get_compile_time_arg_val(CT_NAUX);
constexpr uint32_t IN0_PAGES = BT * D_T;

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

XVLA_NOINL void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flag_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, false);
        noc_async_write_barrier();
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n, false);
    noc_async_write_barrier();
}

struct Me {
    uint32_t role, x, y, head, own_n, kg, ng;
    uint32_t q0x, q0y, kx, ky, vx, vy, phx, phy, rlx, rly;
    uint32_t ox[4], oy[4];
    uint32_t h0x, h0y, h1x, h1y, hsx, hsy;
    Rect row, rqkv, rmlp, rown, rall;
    uint32_t arena;
    bool has(uint32_t b) const { return (role & b) != 0; }
};
Me me;

XVLA_OS void load_args() {
    me.role  = rta(A_ROLE);
    me.x     = rta(A_X);
    me.y     = rta(A_Y);
    me.head  = rta(A_HEAD);
    me.own_n = rta(A_OWN_N);
    me.kg    = rta(A_KG);
    me.ng    = rta(A_NG);
    me.q0x   = rta(A_Q0_X);   me.q0y = rta(A_Q0_Y);
    me.kx    = rta(A_K_X);    me.ky  = rta(A_K_Y);
    me.vx    = rta(A_V_X);    me.vy  = rta(A_V_Y);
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
    noc_semaphore_inc(get_noc_addr(me.h0x, me.h0y, sem_arr), 1);
    if (me.has(R_H0)) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(
            sem_go, mcast_addr(me.rall.x0, me.rall.y0, me.rall.x1, me.rall.y1, sem_go), me.rall.n, false);
        noc_async_write_barrier();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    if (me.has(R_MLP | R_OWN | R_PHUB | R_HSTAT)) {
        cb_reserve_back(CB_CONST, N_CONST);
        const uint32_t a = get_write_ptr(CB_CONST);
        for (uint32_t i = 0; i < N_CONST; ++i) rdp(C_CONST, T16, i, a + i * T16);
        noc_async_read_barrier();
        cb_push_back(CB_CONST, N_CONST);
    }

    if (me.has(R_Q0)) {
        cb_reserve_back(CB_MSK, BT);
        const uint32_t a = get_write_ptr(CB_MSK);
        for (uint32_t t = 0; t < BT; ++t) rdp(C_MSK, T16, t, a + t * T16);
        noc_async_read_barrier();
        cb_push_back(CB_MSK, BT);
    }

    // Owners load initial [img0(2t), bart_pos0(2t), txt_plus_pos(TXT_T)] into CB_IN16!
    if (me.has(R_OWN)) {
        cb_point(CB_IN16, me.arena + OWN_I16_OFF, VIEW_T + BT, T16);
        cb_reserve_back(CB_IN16, VIEW_T + BT);
        const uint32_t a = get_write_ptr(CB_IN16);
        for (uint32_t r = 0; r < VIEW_T; ++r) {
            rdp(C_IMG, T16, r * D_T + me.own_n, a + r * T16);
            rdp(C_BPOS0, T16, r * D_T + me.own_n, a + (VIEW_T + r) * T16);
        }
        for (uint32_t r = 0; r < TXT_T; ++r) {
            rdp(C_TXT, T16, r * D_T + me.own_n, a + (2 * VIEW_T + r) * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_IN16, VIEW_T + BT);
    }
}

XVLA_OS void run_h0() {
    const uint32_t in0 = cbase(CB_IN0);
    uint32_t x_arr_tgt = 0, x_rdy_tgt = 0, x_gen = 0;

    // 1. 12 BART layers: LN_emb/final_LN -> QKV (48), sa_LN -> MLP (64)
    for (uint32_t l = 0; l < N_L; ++l) {
        x_arr_tgt += D_T;
        wait_ge(S_X_ARR, x_arr_tgt);
        x_rdy_tgt += 48;
        wait_ge(S_X_RDY, x_rdy_tgt);
        ++x_gen;
        mcast_round(me.rqkv, in0, in0, IN0_PAGES * T8, S_SRC0 + 0, S_X_FLAG, x_gen);

        x_arr_tgt += D_T;
        wait_ge(S_X_ARR, x_arr_tgt);
        x_rdy_tgt += 64;
        wait_ge(S_X_RDY, x_rdy_tgt);
        ++x_gen;
        mcast_round(me.rmlp, in0, in0, IN0_PAGES * T8, S_SRC0 + 1, S_X_FLAG, x_gen);
    }

    // 2. Final BART output (after layer 11 final_LN) -> mcast to R_OWN (32) for vlm_proj!
    x_arr_tgt += D_T;
    wait_ge(S_X_ARR, x_arr_tgt);
    x_rdy_tgt += 32;
    wait_ge(S_X_RDY, x_rdy_tgt);
    ++x_gen;
    mcast_round(me.rown, in0, in0, IN0_PAGES * T8, S_SRC0 + 2, S_X_FLAG, x_gen);

    // 3. Load each real aux camera (1..NAUX) from Stage 1 img_feats -> mcast bf16 to R_OWN for aux_visual_proj!
    for (uint32_t c = 0; c < NAUX; ++c) {
        const uint32_t page0 = (1 + c) * VIEW_T * D_T;
        for (uint32_t i = 0; i < VIEW_T * D_T; ++i) {
            rdp(C_IMG, T16, page0 + i, in0 + i * T16);
        }
        noc_async_read_barrier();
        wait_ge(S_AUX_RDY, D_T * (c + 1));
        mcast_round(me.rown, in0, in0, VIEW_T * D_T * T16, S_SRC0 + 3, S_AUX_FLAG, c + 1);
    }
}

XVLA_OS void run_h1() {
    const uint32_t ctx8 = cbase(CB_IN0);
    for (uint32_t l = 0; l < N_L; ++l) {
        wait_ge(S_CTX_ARR, NH * (l + 1));  // 16 R_Q0 cores
        wait_ge(S_CTX_RDY, D_T * (l + 1)); // 32 R_OWN cores
        mcast_round(me.rown, ctx8, ctx8, IN0_PAGES * T8, S_SRC0 + 0, S_CTX_FLAG, l + 1);
    }
}

XVLA_OS void run_phub() {
    const uint32_t sum_a = cbase(CB_IN0);
    const uint32_t sto_a = me.arena + LN_STO_OFF;
    const uint32_t row_id = me.y;
    for (uint32_t k = 0; k < 2 * N_L + 1; ++k) {
        cb_point(CB_SUM, sum_a, 8 * BT, T32);
        cb_point(CB_STO, sto_a, BT, T32);
        cb_reserve_back(CB_SUM, 8 * BT);
        wait_ge(S_STO_ARR, 8 * (k + 1));
        cb_push_back(CB_SUM, 8 * BT);

        cb_wait_front(CB_STO, BT);
        write_to(get_read_ptr(CB_STO), me.hsx, me.hsy, sum_a + row_id * BT * T32, BT * T32);
        noc_async_write_barrier();
        inc_at(me.hsx, me.hsy, S_STO_ARR);
        cb_pop_front(CB_STO, BT);
    }
}

XVLA_OS void run_hstat() {
    const uint32_t sum_a = cbase(CB_IN0);
    const uint32_t mr_a = cbase(CB_MR);
    for (uint32_t k = 0; k < 2 * N_L + 1; ++k) {
        cb_point(CB_SUM, sum_a, 4 * BT, T32);
        cb_reserve_back(CB_SUM, 4 * BT);
        wait_ge(S_STO_ARR, 4 * (k + 1));
        cb_push_back(CB_SUM, 4 * BT);

        cb_wait_front(CB_MR, 2 * BT);
        mcast_round(me.rown, mr_a, mr_a, 2 * BT * T32, S_SRC0 + 0, S_MR_FLAG, k + 1);
        cb_pop_front(CB_MR, 2 * BT);
    }
}

XVLA_NOINL void owner_postln_exchange(uint32_t& ln_gen) {
    cb_point(CB_STO, me.arena + OWN_STO_OFF, BT, T32);
    cb_wait_front(CB_STO, BT);
    write_to(get_read_ptr(CB_STO), me.phx, me.phy, cbase(CB_IN0) + me.x * BT * T32, BT * T32);
    noc_async_write_barrier();
    inc_at(me.phx, me.phy, S_STO_ARR);
    cb_pop_front(CB_STO, BT);

    cb_reserve_back(CB_MR, 2 * BT);
    ++ln_gen;
    wait_ge(S_MR_FLAG, ln_gen);
    cb_push_back(CB_MR, 2 * BT);

    cb_point(CB_XS, me.arena + OWN_XS_OFF, BT, T8);
    cb_wait_front(CB_XS, BT);
    const uint32_t lxs = get_read_ptr(CB_XS);
    const uint32_t in0 = cbase(CB_IN0);
    for (uint32_t r = 0; r < BT; ++r) {
        write_to(lxs + r * T8, me.h0x, me.h0y, in0 + (r * D_T + me.own_n) * T8, T8);
    }
    noc_async_write_barrier();
    inc_at(me.h0x, me.h0y, S_X_ARR);
    cb_pop_front(CB_XS, BT);
}

XVLA_OS void run_mlp_core() {
    const uint32_t A = me.arena;
    const uint32_t in0 = cbase(CB_IN0);
    cb_point(CB_IN0, in0, IN0_PAGES, T8);
    uint32_t ln_gen = 0, x_gen = 0;

    if (me.has(R_Q0)) {
        inc_at(me.kx, me.ky, S_KV_RDY);
        inc_at(me.vx, me.vy, S_KV_RDY);
    }

    // Prologue: layernorm_embedding on R_OWN!
    if (me.has(R_OWN)) {
        owner_postln_exchange(ln_gen);
    }

    for (uint32_t l = 0; l < N_L; ++l) {
        // 1. x -> R_QKV (48)
        ++x_gen;
        if (me.has(R_Q0 | R_K | R_V)) {
            cb_reserve_back(CB_IN0, IN0_PAGES);
            inc_at(me.h0x, me.h0y, S_X_RDY);
            wait_ge(S_X_FLAG, x_gen);
            cb_push_back(CB_IN0, IN0_PAGES);
        }

        // 2. QKV -> single-pass Attn on R_Q0 (16) -> H1
        if (me.has(R_Q0)) {
            cb_point(CB_KV, A + AT_KV_OFF, 2 * BT * HD_T, T8);
            cb_point(CB_CTXO, A + AT_CTXO_OFF, BT * HD_T, T8);
            cb_reserve_back(CB_KV, 2 * BT * HD_T);
            wait_ge(S_K_FLAG, l + 1);
            wait_ge(S_V_FLAG, l + 1);
            cb_push_back(CB_KV, 2 * BT * HD_T);

            cb_wait_front(CB_CTXO, BT * HD_T);
            const uint32_t lc = get_read_ptr(CB_CTXO);
            for (uint32_t r = 0; r < BT; ++r) {
                write_to(lc + r * HD_T * T8, me.h1x, me.h1y, in0 + (r * D_T + me.head * HD_T) * T8, HD_T * T8);
            }
            noc_async_write_barrier();
            inc_at(me.h1x, me.h1y, S_CTX_ARR);
            cb_pop_front(CB_CTXO, BT * HD_T);
        } else if (me.has(R_K)) {
            cb_point(CB_KV, A + AT_KV_OFF, BT * HD_T, T8);
            cb_wait_front(CB_KV, BT * HD_T);
            wait_ge(S_KV_RDY, l + 1);
            write_to(get_read_ptr(CB_KV), me.q0x, me.q0y, A + AT_KV_OFF, BT * HD_T * T8);
            noc_async_write_barrier();
            inc_at(me.q0x, me.q0y, S_K_FLAG);
            cb_pop_front(CB_KV, BT * HD_T);
        } else if (me.has(R_V)) {
            cb_point(CB_KV, A + AT_KV_OFF, BT * HD_T, T8);
            cb_wait_front(CB_KV, BT * HD_T);
            wait_ge(S_KV_RDY, l + 1);
            write_to(get_read_ptr(CB_KV), me.q0x, me.q0y, A + AT_KV_OFF + BT * HD_T * T8, BT * HD_T * T8);
            noc_async_write_barrier();
            inc_at(me.q0x, me.q0y, S_V_FLAG);
            cb_pop_front(CB_KV, BT * HD_T);
        }

        // 3. Owners: O_proj + res -> Post-LN self_attn_layer_norm!
        if (me.has(R_OWN)) {
            cb_point(CB_CTX8, in0, IN0_PAGES, T8);
            cb_reserve_back(CB_CTX8, IN0_PAGES);
            inc_at(me.h1x, me.h1y, S_CTX_RDY);
            wait_ge(S_CTX_FLAG, l + 1);
            cb_push_back(CB_CTX8, IN0_PAGES);
            owner_postln_exchange(ln_gen);
        }

        // 4. MLP FC1 + GELU -> Row 1D mcast -> FC2 -> Owner reduce + Post-LN final_layer_norm!
        ++x_gen;
        cb_reserve_back(CB_IN0, IN0_PAGES);
        inc_at(me.h0x, me.h0y, S_X_RDY);
        wait_ge(S_X_FLAG, x_gen);
        cb_push_back(CB_IN0, IN0_PAGES);

        cb_point(CB_H, A + ML_H_OFF, 2 * BT, T8);
        cb_point(CB_HG, A + ML_HG_OFF, 16 * BT, T8);
        cb_point(CB_DP, A + ML_DP_OFF, 4 * BT, T8);

        cb_wait_front(CB_H, 2 * BT);
        const uint32_t lh = get_read_ptr(CB_H);
        for (uint32_t r = 0; r < BT; ++r) {
            write_to(lh + r * 2 * T8, me.rlx, me.rly, A + ML_HG_OFF + (r * 16 + me.ng * 2) * T8, 2 * T8);
        }
        noc_async_write_barrier();
        inc_at(me.rlx, me.rly, S_H_ARR);
        cb_pop_front(CB_H, 2 * BT);

        if (me.has(R_ROWLEAD)) {
            wait_ge(S_H_ARR, 8 * (l + 1));
            wait_ge(S_H_RDY, 7 * (l + 1));
            cb_reserve_back(CB_HG, 16 * BT);
            mcast_round(me.row, A + ML_HG_OFF, A + ML_HG_OFF, 16 * BT * T8, S_SRC0 + 0, S_H_FLAG, l + 1);
            cb_push_back(CB_HG, 16 * BT);
        } else {
            cb_reserve_back(CB_HG, 16 * BT);
            inc_at(me.rlx, me.rly, S_H_RDY);
            wait_ge(S_H_FLAG, l + 1);
            cb_push_back(CB_HG, 16 * BT);
        }

        cb_wait_front(CB_DP, 4 * BT);
        const uint32_t ldp = get_read_ptr(CB_DP);
        for (uint32_t i = 0; i < 4; ++i) {
            write_to(ldp + i * BT * T8, me.ox[i], me.oy[i], A + ML_RED_OFF + me.kg * BT * T8, BT * T8);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < 4; ++i) inc_at(me.ox[i], me.oy[i], S_RED_ARR);
        cb_pop_front(CB_DP, 4 * BT);

        if (me.has(R_OWN)) {
            cb_point(CB_RED, A + ML_RED_OFF, 8 * BT, T8);
            cb_reserve_back(CB_RED, 8 * BT);
            wait_ge(S_RED_ARR, 8 * (l + 1));
            cb_push_back(CB_RED, 8 * BT);
            owner_postln_exchange(ln_gen);
        }

        if (l + 1 < N_L && me.has(R_Q0)) {
            inc_at(me.kx, me.ky, S_KV_RDY);
            inc_at(me.vx, me.vy, S_KV_RDY);
        }
    }

    // Epilogue on R_OWN: vlm_proj + aux_visual_proj + spt_pos -> write directly to DRAM x_ctx!
    if (me.has(R_OWN)) {
        // 1. Receive final BART enc_out in CB_IN0 (bfp8)
        ++x_gen;
        cb_reserve_back(CB_IN0, IN0_PAGES);
        inc_at(me.h0x, me.h0y, S_X_RDY);
        wait_ge(S_X_FLAG, x_gen);
        cb_push_back(CB_IN0, IN0_PAGES);

        // Load spt_pos for vlm_proj [0..BT-1] into CB_IN16!
        cb_point(CB_IN16, A + OWN_I16_OFF, BT, T16);
        cb_reserve_back(CB_IN16, BT);
        const uint32_t ap = get_write_ptr(CB_IN16);
        for (uint32_t r = 0; r < BT; ++r) rdp(C_SPOS, T16, r * D_T + me.own_n, ap + r * T16);
        noc_async_read_barrier();
        cb_push_back(CB_IN16, BT);

        // Receive vlm_proj output [BT] bf16 tiles in CB_OUT16 -> write to DRAM x_ctx[0..BT-1, own_n]!
        cb_point(CB_OUT16, A + AT_Q_OFF, BT, T16);
        cb_wait_front(CB_OUT16, BT);
        const uint32_t lq = get_read_ptr(CB_OUT16);
        for (uint32_t r = 0; r < BT; ++r) wrp(C_XCTX, T16, r * D_T + me.own_n, lq + r * T16);
        noc_async_write_barrier();
        cb_pop_front(CB_OUT16, BT);

        // 2. Aux cameras: receive bf16 aux_img in CB_AUX16 -> aux_visual_proj + spt_pos -> write DRAM x_ctx!
        for (uint32_t c = 0; c < NAUX; ++c) {
            cb_point(CB_AUX16, in0, VIEW_T * D_T, T16);
            cb_reserve_back(CB_AUX16, VIEW_T * D_T);
            inc_at(me.h0x, me.h0y, S_AUX_RDY);
            wait_ge(S_AUX_FLAG, c + 1);
            cb_push_back(CB_AUX16, VIEW_T * D_T);

            cb_point(CB_IN16, A + OWN_I16_OFF, VIEW_T, T16);
            cb_reserve_back(CB_IN16, VIEW_T);
            const uint32_t aps = get_write_ptr(CB_IN16);
            const uint32_t row0 = BT + c * VIEW_T;
            for (uint32_t r = 0; r < VIEW_T; ++r) rdp(C_SPOS, T16, (row0 + r) * D_T + me.own_n, aps + r * T16);
            noc_async_read_barrier();
            cb_push_back(CB_IN16, VIEW_T);

            cb_point(CB_OUT16, A + AT_Q_OFF, VIEW_T, T16);
            cb_wait_front(CB_OUT16, VIEW_T);
            const uint32_t la = get_read_ptr(CB_OUT16);
            for (uint32_t r = 0; r < VIEW_T; ++r) wrp(C_XCTX, T16, (row0 + r) * D_T + me.own_n, la + r * T16);
            noc_async_write_barrier();
            cb_pop_front(CB_OUT16, VIEW_T);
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
