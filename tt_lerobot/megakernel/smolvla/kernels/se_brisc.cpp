// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (SMOL_EXPERT) BRISC (NoC 1): ZERO-global-barrier dataflow exchanges (v2, 2x parallel K_QKV!).
//   - R_Q (== R_ATTN): Q stays 100% TRISC-local in CB_Q (ZERO Q copy, ZERO Q unicast, ZERO odd-layer QKV->ATTN sync!)
//   - R_K0 (x=6), R_K1 (x=7), R_V (y=5): 1D unlinked row multicasts into R_Q's CB_KSV (even layers only!)
#include "api/dataflow/dataflow_api.h"
#include "se_defs.hpp"

using namespace smol;
using namespace se;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t RT = get_compile_time_arg_val(CT_RT);
constexpr uint32_t IN0_PAGES = RT * E_D;
constexpr uint32_t CTX_PAGES = RT * E_NQ;
constexpr uint32_t NATT_X = 3 * RT;  // 6 (RT=2) or 3 (RT=1)
constexpr uint32_t N_QKV_EV_RDY = 25 * RT;               // 50 (RT=2: 30 Q + 10 K + 10 V) or 25 (RT=1)
constexpr uint32_t N_RQKV_EV_DEST = (RT == 2) ? 56u : 48u;
constexpr uint32_t N_QKV_OD_RDY = 15 * RT;               // 30 (RT=2) or 15 (RT=1)
constexpr uint32_t LAYER_KV_TILES = 2 * PT * E_HD;
constexpr uint32_t LAYER_KV_BYTES = LAYER_KV_TILES * T8;

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
SMOL_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, bdram(arg, z), l1);
}
SMOL_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
    while (s_read(w) < v) {
    }
}
FORCE_INLINE void write_to(uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t bytes) {
    noc_async_write(src, get_noc_addr(x, y, dst), bytes);
}

struct Rect {
    uint32_t x0, y0, x1, y1, n;
};

FORCE_INLINE void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flag_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n);
    noc_async_writes_flushed();
}

FORCE_INLINE void mcast_unlinked(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flag_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, false);
        noc_async_write_barrier();
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n);
    noc_async_writes_flushed();
}

struct Me {
    uint32_t role, x, y, myx, myy, head, att_r, att_g, owner_n, kg, ng, nc, rlx, rly;
    uint32_t ox[3], oy[3];
    uint32_t h0x, h0y, h1x, h1y;
    Rect kvrow, row, rqkv_ev, rqkv_od, rmlp, rown, rall;
    uint32_t num_steps;
    bool has(uint32_t b) const { return (role & b) != 0; }
};

Me me;

SMOL_OS void load_args() {
    me.role = rta(A_ROLE);
    me.x = rta(A_X);
    me.y = rta(A_Y);
    me.myx = rta(A_MYX);
    me.myy = rta(A_MYY);
    me.head = rta(A_HEAD);
    me.att_r = rta(A_ATT_R);
    me.att_g = rta(A_ATT_G);
    // R_K0, R_K1, R_V are all OUTSIDE (0..NATT_X-1, g) -> NATT_X dests!
    me.kvrow = {rta(A_KVROW_X0), rta(A_KVROW_Y0), rta(A_KVROW_X1), rta(A_KVROW_Y1), NATT_X};
    me.owner_n = rta(A_OWNER_N);
    me.kg = rta(A_MLP_KG);
    me.ng = rta(A_MLP_NG);
    me.nc = rta(A_MLP_NC);
    me.rlx = rta(A_ROWL_X);
    me.rly = rta(A_ROWL_Y);
    me.row = {rta(A_ROW_X0), rta(A_ROW_Y0), rta(A_ROW_X1), rta(A_ROW_Y1), 7};
    for (uint32_t i = 0; i < 3; ++i) {
        me.ox[i] = rta(A_OWNX0 + i);
        me.oy[i] = rta(A_OWNY0 + i);
    }
    me.h0x = cra(C_H0_X);
    me.h0y = cra(C_H0_Y);
    me.h1x = cra(C_H1_X);
    me.h1y = cra(C_H1_Y);
    me.rqkv_ev = {cra(C_RQKV_EV_X0), cra(C_RQKV_EV_X0 + 1), cra(C_RQKV_EV_X0 + 2), cra(C_RQKV_EV_X0 + 3), N_RQKV_EV_DEST};
    me.rqkv_od = {cra(C_RQKV_OD_X0), cra(C_RQKV_OD_X0 + 1), cra(C_RQKV_OD_X0 + 2), cra(C_RQKV_OD_X0 + 3), N_QKV_OD_RDY};
    me.rmlp = {cra(C_RMLP_X0), cra(C_RMLP_X0 + 1), cra(C_RMLP_X0 + 2), cra(C_RMLP_X0 + 3), 64};
    me.rown = {cra(C_ROWN_X0), cra(C_ROWN_X0 + 1), cra(C_ROWN_X0 + 2), cra(C_ROWN_X0 + 3), 24};
    me.rall = {cra(C_RALL_X0), cra(C_RALL_X0 + 1), cra(C_RALL_X0 + 2), cra(C_RALL_X0 + 3), NCORES - 1};
}

SMOL_OS void boot_and_prologue() {
    for (uint32_t w = 0; w < S_WORDS; ++w) {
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
    cb_push_back(CB_CTRL, 1);

    const bool computes = (me.role & (R_Q | R_K0 | R_K1 | R_V0 | R_V1 | R_OWNER | R_MLP | R_H0)) != 0;
    if (computes) {
        cb_reserve_back(CB_CONST, CST_N);
        const uint32_t a = get_write_ptr(CB_CONST);
        for (uint32_t i = 0; i < CST_N; ++i) {
            rdp(C_CONST, T16, i, a + i * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_CONST, CST_N);
    }

    // Resident single-row RoPE tables [even(4) | odd(4)] on R_Q, R_K0, R_K1!
    if (me.has(R_Q | R_K0 | R_K1)) {
        cb_reserve_back(CB_TAB, 8);
        const uint32_t a = get_write_ptr(CB_TAB);
        const uint32_t r = me.att_r;
        rdp(C_COS_EV, T16, r * 2 + 0, a + 0 * T16);
        rdp(C_SIN_EV, T16, r * 2 + 0, a + 1 * T16);
        rdp(C_COS_EV, T16, r * 2 + 1, a + 2 * T16);
        rdp(C_SIN_EV, T16, r * 2 + 1, a + 3 * T16);
        if (me.has(R_Q)) {
            rdp(C_COS_OD, T16, r * 2 + 0, a + 4 * T16);
            rdp(C_SIN_OD, T16, r * 2 + 0, a + 5 * T16);
            rdp(C_COS_OD, T16, r * 2 + 1, a + 6 * T16);
            rdp(C_SIN_OD, T16, r * 2 + 1, a + 7 * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_TAB, 8);
    }

    // Resident masks + ALL 16 layers of bfp8 KV caches into CB_KVSTORE on R_Q (== R_ATTN)!
    if (me.has(R_Q)) {
        cb_reserve_back(CB_MSK, PT + RT);
        const uint32_t am = get_write_ptr(CB_MSK);
        for (uint32_t t = 0; t < PT; ++t) {
            rdp(C_PMASK, T16, t, am + t * T16);
        }
        for (uint32_t s = 0; s < RT; ++s) {
            rdp(C_SMASK, T16, me.att_r * RT + s, am + (PT + s) * T16);
        }
        const uint32_t kvbase = cbase(CB_KVSTORE);
        const uint32_t g = me.att_g;
        for (uint32_t l = me.x; l < E_L; l += NATT_X) {
            const uint32_t ldst = kvbase + l * LAYER_KV_BYTES;
            for (uint32_t t = 0; t < PT; ++t) {
                for (uint32_t d = 0; d < E_HD; ++d) {
                    // Store K in [d, t] layout for ONE ct=PT, rt=1 block Q@K^T!
                    rdp(C_KC0 + l, T8, t * E_NKV + g * E_HD + d, ldst + (d * PT + t) * T8);
                    rdp(C_VC0 + l, T8, t * E_NKV + g * E_HD + d, ldst + ((PT + t) * E_HD + d) * T8);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_MSK, PT + RT);
        const uint32_t rx0 = me.kvrow.x0, ry0 = me.kvrow.y0, rx1 = me.kvrow.x1, ry1 = me.kvrow.y1;
        for (uint32_t l = me.x; l < E_L; l += NATT_X) {
            const uint32_t ldst = kvbase + l * LAYER_KV_BYTES;
            noc_async_write_multicast(ldst, mcast_addr(rx0, ry0, rx1, ry1, ldst), LAYER_KV_BYTES, NATT_X - 1, false);
        }
        noc_async_write_barrier();
        for (uint32_t px = 0; px < NATT_X; ++px) {
            if (px != me.x) {
                inc_at(cra(C_ATTX0 + px), me.myy, S_KVBOOT);
            }
        }
        wait_ge(S_KVBOOT, NATT_X - 1);
    }

    if (me.has(R_OWNER)) {
        cb_reserve_back(CB_BIAS, 17);
        const uint32_t ab = get_write_ptr(CB_BIAS);
        for (uint32_t s = 0; s < me.num_steps; ++s) {
            rdp(C_SBIAS, T16, s * E_D + me.owner_n, ab + s * T16);
        }
        rdp(C_BMLPO, T16, me.owner_n, ab + 16 * T16);
        noc_async_read_barrier();
        cb_push_back(CB_BIAS, 17);
    }

    if (me.has(R_H0)) {
        cb_reserve_back(CB_BIAS, 17);
        rdp(C_BOUT, T16, 0, get_write_ptr(CB_BIAS));
        cb_reserve_back(CB_PL, RT);
        const uint32_t an = get_write_ptr(CB_PL);
        for (uint32_t r = 0; r < RT; ++r) {
            rdp(C_NOISE, T32, r, an + r * T32);
        }
        noc_async_read_barrier();
        cb_push_back(CB_BIAS, 17);
        cb_push_back(CB_PL, RT);
    }
}

SMOL_OS void run_h0() {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t rstd_dst = cbase(CB_RSTD);
    const uint32_t rout = cbase(CB_ROUT);
#ifdef SMOL_PROFILE
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_KVSTORE));
    uint32_t pi = 0;
    auto stp = [&](uint32_t s) {
        if (s == 1 && pi < 256) {
            prof[pi++] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        }
    };
#else
    auto stp = [&](uint32_t) {};
#endif
    uint32_t x_arr_tgt = 0;
    uint32_t xrdy_tgt = 0;
    uint32_t g = 0;

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        stp(s);
        cb_wait_front(CB_XT16, RT);
        wait_ge(S_XT_RDY, E_D * (s + 1));
        mcast_round(me.rown, get_read_ptr(CB_XT16), cbase(CB_XT16), RT * T16, S_SRC0 + 0, S_XT_FLAG, s + 1);
        cb_pop_front(CB_XT16, RT);

        wait_ge(S_H1_ARR, E_D * (s + 1));
        stp(s);
        wait_ge(S_H1_RDY, E_D * (s + 1));
        mcast_round(me.rown, in0, in0, RT * E_D * T8, S_SRC0 + 1, S_H1_FLAG, s + 1);

        for (uint32_t l = 0; l < E_L; ++l, ++g) {
            const bool is_cross = (l & 1u) != 0;
            cb_reserve_back(CB_IN0, IN0_PAGES);
            x_arr_tgt += E_D;
            wait_ge(S_X_ARR, x_arr_tgt);
            cb_push_back(CB_IN0, IN0_PAGES);
            stp(s);

            const Rect& rq = is_cross ? me.rqkv_od : me.rqkv_ev;
            xrdy_tgt += is_cross ? N_QKV_OD_RDY : N_QKV_EV_RDY;
            wait_ge(S_X_RDY, xrdy_tgt);
            mcast_round(rq, in0, in0, RT * E_D * T8, S_SRC0 + 2, S_X_FLAG, g + 1);
            stp(s);
            cb_wait_front(CB_ROUT, RT);
            mcast_round(rq, rout, rstd_dst, RT * T32, S_SRC0 + 3, S_R_FLAG, g + 1);
            cb_pop_front(CB_ROUT, RT);
            stp(s);

            cb_reserve_back(CB_IN0, IN0_PAGES);
            wait_ge(S_XM_ARR, E_D * (g + 1));
            cb_push_back(CB_IN0, IN0_PAGES);
            stp(s);

            wait_ge(S_XM_RDY, E_I * (g + 1));
            mcast_round(me.rmlp, in0, in0, RT * E_D * T8, S_SRC0 + 4, S_XM_FLAG, g + 1);
            stp(s);
            cb_wait_front(CB_ROUT, RT);
            mcast_round(me.rmlp, rout, rstd_dst, RT * T32, S_SRC0 + 5, S_RP_FLAG, g + 1);
            cb_pop_front(CB_ROUT, RT);
            stp(s);
        }

        cb_reserve_back(CB_IN0, IN0_PAGES);
        x_arr_tgt += E_D;
        wait_ge(S_X_ARR, x_arr_tgt);
        cb_push_back(CB_IN0, IN0_PAGES);
        stp(s);
    }

    cb_wait_front(CB_ROUT, RT);
    const uint32_t l32 = get_read_ptr(CB_ROUT);
#ifdef SMOL_PROFILE
    asm volatile("fence" ::: "memory");
    wrp(C_OUT, T32, 0, cbase(CB_KVSTORE));
#else
    for (uint32_t r = 0; r < RT; ++r) {
        wrp(C_OUT, T32, r, l32 + r * T32);
    }
#endif
    noc_async_write_barrier();
    cb_pop_front(CB_ROUT, RT);
}

SMOL_OS void run_h1() {
    const uint32_t ctx8 = cbase(CB_CTX8);
    const uint32_t ngen = me.num_steps * E_L;
    for (uint32_t g = 0; g < ngen; ++g) {
        wait_ge(S_CTX_ARR, E_HQ * RT * (g + 1));
        wait_ge(S_CTX_RDY, E_D * (g + 1));
        mcast_round(me.rown, ctx8, ctx8, CTX_PAGES * T8, S_SRC0 + 0, S_CTX_FLAG, g + 1);
    }
}

SMOL_OS void run_owner() {
    const uint32_t in0 = cbase(CB_IN0);
    uint32_t g = 0;
    for (uint32_t s = 0; s < me.num_steps; ++s) {
        cb_reserve_back(CB_XT16, RT);
        inc_at(me.h0x, me.h0y, S_XT_RDY);
        wait_ge(S_XT_FLAG, s + 1);
        cb_push_back(CB_XT16, RT);

        cb_wait_front(CB_XS, RT);
        const uint32_t lh1 = get_read_ptr(CB_XS);
        for (uint32_t r = 0; r < RT; ++r) {
            write_to(lh1 + r * T8, me.h0x, me.h0y, in0 + (r * E_D + me.owner_n) * T8, T8);
        }
        noc_async_write_barrier();
        inc_at(me.h0x, me.h0y, S_H1_ARR);
        cb_pop_front(CB_XS, RT);

        cb_reserve_back(CB_IN0, IN0_PAGES);
        inc_at(me.h0x, me.h0y, S_H1_RDY);
        wait_ge(S_H1_FLAG, s + 1);
        cb_push_back(CB_IN0, IN0_PAGES);

        cb_wait_front(CB_XS, RT);
        const uint32_t lx0 = get_read_ptr(CB_XS);
        for (uint32_t r = 0; r < RT; ++r) {
            write_to(lx0 + r * T8, me.h0x, me.h0y, in0 + (r * E_D + me.owner_n) * T8, T8);
        }
        noc_async_write_barrier();
        inc_at(me.h0x, me.h0y, S_X_ARR);
        cb_pop_front(CB_XS, RT);

        for (uint32_t l = 0; l < E_L; ++l, ++g) {
            cb_reserve_back(CB_CTX8, CTX_PAGES);
            inc_at(me.h1x, me.h1y, S_CTX_RDY);
            wait_ge(S_CTX_FLAG, g + 1);
            cb_push_back(CB_CTX8, CTX_PAGES);

            cb_wait_front(CB_XS, RT);
            const uint32_t lxm = get_read_ptr(CB_XS);
            for (uint32_t r = 0; r < RT; ++r) {
                write_to(lxm + r * T8, me.h0x, me.h0y, in0 + (r * E_D + me.owner_n) * T8, T8);
            }
            noc_async_write_barrier();
            inc_at(me.h0x, me.h0y, S_XM_ARR);
            cb_pop_front(CB_XS, RT);

            cb_reserve_back(CB_RED, 8 * RT);
            wait_ge(S_RED_ARR, 8 * (g + 1));
            cb_push_back(CB_RED, 8 * RT);

            cb_wait_front(CB_XS, RT);
            const uint32_t lx = get_read_ptr(CB_XS);
            for (uint32_t r = 0; r < RT; ++r) {
                write_to(lx + r * T8, me.h0x, me.h0y, in0 + (r * E_D + me.owner_n) * T8, T8);
            }
            noc_async_write_barrier();
            inc_at(me.h0x, me.h0y, S_X_ARR);
            cb_pop_front(CB_XS, RT);
        }
    }
}

SMOL_OS void run_mlp_core() {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t ngen = me.num_steps * E_L;
    uint32_t even_g = 0;

    for (uint32_t g = 0; g < ngen; ++g) {
        const uint32_t l = g & 15u;
        const bool is_cross = (l & 1u) != 0;

        // 1. QKV receive + single-row K/V 1D row multicast (Q stays 100% TRISC-local in CB_Q!)
        const bool do_qkv = me.has(R_Q) || (!is_cross && me.has(R_K0 | R_K1 | R_V0 | R_V1));
        if (do_qkv) {
            cb_reserve_back(CB_IN0, IN0_PAGES);
            cb_reserve_back(CB_RSTD, RT);
            inc_at(me.h0x, me.h0y, S_X_RDY);
            wait_ge(S_X_FLAG, g + 1);
            cb_push_back(CB_IN0, IN0_PAGES);
            wait_ge(S_R_FLAG, g + 1);
            cb_push_back(CB_RSTD, RT);

            if (me.has(R_K0 | R_K1)) {
                cb_wait_front(CB_QKVO, E_HD);
                const uint32_t r = me.att_r;
                const uint32_t flg = (r == 0) ? S_KS0_FLAG : S_KS1_FLAG;
                // 1 contiguous 4 KB multicast per K row -> minimal NoC-1 multicast contention!
                mcast_unlinked(
                    me.kvrow, get_read_ptr(CB_QKVO), cbase(CB_KSV) + r * E_HD * T16, E_HD * T16, S_SRC0 + 0, flg,
                    even_g + 1);
                cb_pop_front(CB_QKVO, E_HD);
            } else if (me.has(R_V0 | R_V1)) {
                cb_wait_front(CB_QKVO, E_HD);
                const uint32_t r = me.att_r;
                const uint32_t flg = (r == 0) ? S_VS0_FLAG : S_VS1_FLAG;
                mcast_unlinked(
                    me.kvrow, get_read_ptr(CB_QKVO), cbase(CB_KSV) + (2 * RT + r * E_HD) * T16, E_HD * T16, S_SRC0 + 1,
                    flg, even_g + 1);
                cb_pop_front(CB_QKVO, E_HD);
            }
        }

        // 2. ATTN on R_Q (== R_ATTN): direct 4 KB unlinked multicast to me.rown (Owners) + 0-byte H1 flag!
        if (me.has(R_Q)) {
            if (!is_cross) {
                cb_reserve_back(CB_KSV, 4 * RT);
                wait_ge(S_KS0_FLAG, even_g + 1);
                wait_ge(S_VS0_FLAG, even_g + 1);
                if constexpr (RT == 2) {
                    wait_ge(S_KS1_FLAG, even_g + 1);
                    wait_ge(S_VS1_FLAG, even_g + 1);
                }
                cb_push_back(CB_KSV, 4 * RT);
            }
            cb_wait_front(CB_CTXO, E_HD);
            write_to(
                get_read_ptr(CB_CTXO), me.h1x, me.h1y, cbase(CB_CTX8) + (me.att_r * E_NQ + me.head * E_HD) * T8,
                E_HD * T8);
            noc_async_write_barrier();
            inc_at(me.h1x, me.h1y, S_CTX_ARR);
            cb_pop_front(CB_CTXO, E_HD);
        }

        if (!is_cross) {
            ++even_g;
        }

        // 3. MLP GU
        cb_reserve_back(CB_IN0, IN0_PAGES);
        cb_reserve_back(CB_RSTD, RT);
        inc_at(me.h0x, me.h0y, S_XM_RDY);
        wait_ge(S_XM_FLAG, g + 1);
        cb_push_back(CB_IN0, IN0_PAGES);
        wait_ge(S_RP_FLAG, g + 1);
        cb_push_back(CB_RSTD, RT);

        cb_wait_front(CB_H, RT);
        const uint32_t lh = get_read_ptr(CB_H);
        for (uint32_t r = 0; r < RT; ++r) {
            write_to(lh + r * T8, me.rlx, me.rly, cbase(CB_HG) + (r * 8 + me.ng) * T8, T8);
        }
        noc_async_write_barrier();
        inc_at(me.rlx, me.rly, S_H_ARR);
        cb_pop_front(CB_H, RT);

        // 4. Row-local 17 KB bfp8 H multicast
        if (me.has(R_ROWLEAD)) {
            wait_ge(S_H_ARR, 8 * (g + 1));
            wait_ge(S_H_RDY, 7 * (g + 1));
            cb_reserve_back(CB_HG, 8 * RT);
            mcast_round(me.row, cbase(CB_HG), cbase(CB_HG), 8 * RT * T8, S_SRC0 + 2, S_H_FLAG, g + 1);
            cb_push_back(CB_HG, 8 * RT);
        } else {
            cb_reserve_back(CB_HG, 8 * RT);
            inc_at(me.rlx, me.rly, S_H_RDY);
            wait_ge(S_H_FLAG, g + 1);
            cb_push_back(CB_HG, 8 * RT);
        }

        // 5. MLP DOWN partials (bfp8 -> 4x less NoC traffic than fp32 & 4x faster Owner reduce!) -> Owners
        cb_wait_front(CB_DP, me.nc * RT);
        const uint32_t ldp = get_read_ptr(CB_DP);
        for (uint32_t i = 0; i < me.nc; ++i) {
            write_to(ldp + i * RT * T8, me.ox[i], me.oy[i], cbase(CB_RED) + me.kg * RT * T8, RT * T8);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < me.nc; ++i) {
            inc_at(me.ox[i], me.oy[i], S_RED_ARR);
        }
        cb_pop_front(CB_DP, me.nc * RT);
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
    } else if (me.has(R_OWNER)) {
        run_owner();
    } else if (me.has(R_MLP)) {
        run_mlp_core();
    }
    noc_async_full_barrier();
}
