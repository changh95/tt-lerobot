// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (G05_EXPERT) BRISC (NoC 1): ZERO-global-barrier continuous dataflow exchanges!
//   - Boot: H0 loads 64B ctrl_buf + gathers non-uniform CB addresses (CB_STAT, CB_CTX, CB_RED), multicasts to grid!
//   - Boot prologue: 4-way collaborative L1 bfp8 KV load on R_ATTN + compact AdaRMS load on R_OWNER + RoPE/QKNorm on x=0!
//   - Denoising loop (N steps x 24 layers): ZERO global barriers, ZERO DRAM scratch, ZERO DRAM KV/AdaRMS reads!
#include "api/dataflow/dataflow_api.h"
#include "ge_defs.hpp"

using namespace g05;
using namespace ge;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t LAYER_KV_TILES = 2 * PT * E_HD;
constexpr uint32_t LAYER_KV_BYTES = LAYER_KV_TILES * T8;

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
G05_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, bdram(arg, z), l1);
}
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
    uint32_t role, x, y, myx, myy, head, dtile, att_g, owner_n, kg, ng, rlx, rly;
    uint32_t ox[4], oy[4];
    uint32_t h0x, h0y, h1x, h1y;
    Rect kvcol, row, rqkv, rmlp, rown, rall;
    uint32_t num_steps, h0_stat_addr, h1_ctx_addr, owner_red_addr;
    bool has(uint32_t b) const { return (role & b) != 0; }
};

Me me;

G05_OS void load_args() {
    me.role = rta(A_ROLE);
    me.x = rta(A_X);
    me.y = rta(A_Y);
    me.myx = rta(A_MYX);
    me.myy = rta(A_MYY);
    me.head = rta(A_HEAD);
    me.dtile = rta(A_DTILE);
    me.att_g = rta(A_ATT_G);
    me.kvcol = {rta(A_KVCOL_X0), rta(A_KVCOL_X0 + 1), rta(A_KVCOL_X0 + 2), rta(A_KVCOL_X0 + 3), E_GQA};
    me.owner_n = rta(A_OWNER_N);
    me.kg = rta(A_MLP_KG);
    me.ng = rta(A_MLP_NG);
    me.rlx = rta(A_ROWL_X);
    me.rly = rta(A_ROWL_Y);
    me.row = {rta(A_ROW_X0), rta(A_ROW_X0 + 1), rta(A_ROW_X0 + 2), rta(A_ROW_X0 + 3), 7};
    for (uint32_t i = 0; i < 4; ++i) {
        me.ox[i] = rta(A_OWNX0 + i);
        me.oy[i] = rta(A_OWNY0 + i);
    }
    me.h0x = cra(C_H0_X);
    me.h0y = cra(C_H0_Y);
    me.h1x = cra(C_H1_X);
    me.h1y = cra(C_H1_Y);
    me.rqkv = {cra(C_RQKV_X0), cra(C_RQKV_X0 + 1), cra(C_RQKV_X0 + 2), cra(C_RQKV_X0 + 3), 80};
    me.rmlp = {cra(C_RMLP_X0), cra(C_RMLP_X0 + 1), cra(C_RMLP_X0 + 2), cra(C_RMLP_X0 + 3), 64};
    me.rown = {cra(C_ROWN_X0), cra(C_ROWN_X0 + 1), cra(C_ROWN_X0 + 2), cra(C_ROWN_X0 + 3), 32};
    me.rall = {cra(C_RALL_X0), cra(C_RALL_X0 + 1), cra(C_RALL_X0 + 2), cra(C_RALL_X0 + 3), NCORES - 1};
}

G05_OS void boot_and_prologue() {
    for (uint32_t w = 0; w < S_WORDS; ++w) {
        *s_ptr(w) = 0;
    }
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    const uint32_t ctrl_l1 = cbase(CB_CTRL);
    cb_reserve_back(CB_CTRL, 1);

    // Race-free boot metadata gather into H0's CB_CTRL:
    //   ctrl[0..1] = [num_steps, dt_bits] (H0 reads from DRAM into CB_SCR, copies 0..1)
    //   ctrl[2]    = cbase(CB_STAT)       (written by H0)
    //   ctrl[3]    = cbase(CB_CTX)        (written by H1 to H0 before sem_arr)
    //   ctrl[4]    = cbase(CB_RED)        (written by Owner 0 to H0 before sem_arr)
    if (me.has(R_H0)) {
        const uint32_t tmp = cbase(CB_SCR);
        rdp(C_CTRL, CTRL_BYTES, 0, tmp);
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp);
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_l1);
        d[0] = t[0];
        d[1] = t[1];
        d[2] = cbase(CB_STAT);
        asm volatile("fence" ::: "memory");
    } else if (me.has(R_H1)) {
        *s_ptr(S_SRC0) = cbase(CB_CTX);
        asm volatile("fence" ::: "memory");
        write_to(s_addr(S_SRC0), me.h0x, me.h0y, ctrl_l1 + 16, 16);
        noc_async_write_barrier();
    } else if (me.has(R_OWNER) && me.owner_n == 0) {
        *s_ptr(S_SRC0) = cbase(CB_RED);
        asm volatile("fence" ::: "memory");
        write_to(s_addr(S_SRC0), me.h0x, me.h0y, ctrl_l1 + 32, 16);
        noc_async_write_barrier();
    }

    noc_semaphore_inc(get_noc_addr(me.h0x, me.h0y, sem_arr), 1);
    if (me.has(R_H0)) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        invalidate_l1_cache();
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
    volatile tt_l1_ptr uint32_t* cptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_l1);
    me.num_steps = cptr[0];
    me.h0_stat_addr = cptr[2];
    me.h1_ctx_addr = cptr[4];
    me.owner_red_addr = cptr[8];
    cb_push_back(CB_CTRL, 1);

    const bool computes = me.has(R_QKV_QG | R_QKV_KV | R_OWNER | R_H0);
    if (computes) {
        cb_reserve_back(CB_CONST, CST_BASIC_N);
        const uint32_t a = get_write_ptr(CB_CONST);
        for (uint32_t i = 0; i < CST_BASIC_N; ++i) {
            rdp(C_CONST, T16, i, a + i * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_CONST, CST_BASIC_N);
    }

    // Resident RoPE (4t) + compact packed QK-Norm weights (6t) on x=0 (R_ATTN & R_KNORM)!
    if (me.has(R_ATTN | R_KNORM)) {
        cb_reserve_back(CB_TAB, 10);
        const uint32_t a = get_write_ptr(CB_TAB);
        rdp(C_COS, T16, 0, a + 0 * T16);
        rdp(C_SIN, T16, 0, a + 1 * T16);
        rdp(C_COS, T16, 1, a + 2 * T16);
        rdp(C_SIN, T16, 1, a + 3 * T16);
        const uint32_t qk_off = me.has(R_KNORM) ? 6u : 0u;
        for (uint32_t i = 0; i < 6; ++i) {
            rdp(C_QKNORM, T16, qk_off + i, a + (4 + i) * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_TAB, 10);
    }

    // Resident masks + ALL 6 cross-layer bfp8 KV caches into CB_KVSTORE on R_ATTN (4-way collaborative mcast)!
    if (me.has(R_ATTN)) {
        cb_reserve_back(CB_MSK, PT + 1);
        const uint32_t am = get_write_ptr(CB_MSK);
        for (uint32_t t = 0; t < PT; ++t) {
            rdp(C_PMASK, T16, t, am + t * T16);
        }
        rdp(C_CONST, T16, CST_ZERO, am + PT * T16);

        const uint32_t kvbase = cbase(CB_KVSTORE);
        const uint32_t g = me.att_g;
        const uint32_t hh = me.head & 3u;
        for (uint32_t f = hh; f < E_N_FULL; f += E_GQA) {
            const uint32_t ldst = kvbase + f * LAYER_KV_BYTES;
            for (uint32_t t = 0; t < PT; ++t) {
                for (uint32_t d = 0; d < E_HD; ++d) {
                    // Store prefix K in [d, t] layout for ONE ct=PT, rt=1 ROW_MOP Q@K^T!
                    rdp(C_KC0 + f, T8, t * E_NKV + g * E_HD + d, ldst + (d * PT + t) * T8);
                    rdp(C_VC0 + f, T8, t * E_NKV + g * E_HD + d, ldst + ((PT + t) * E_HD + d) * T8);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_MSK, PT + 1);

        // 1D column multicast each read layer to the other 3 R_ATTN peers in group g (ndst = 3, skips self!)
        for (uint32_t f = hh; f < E_N_FULL; f += E_GQA) {
            const uint32_t ldst = kvbase + f * LAYER_KV_BYTES;
            noc_async_write_multicast(
                ldst, mcast_addr(me.kvcol.x0, me.kvcol.y0, me.kvcol.x1, me.kvcol.y1, ldst), LAYER_KV_BYTES, E_GQA - 1,
                false);
        }
        noc_async_write_barrier();
        for (uint32_t p = 0; p < E_GQA; ++p) {
            if (p != hh) {
                inc_at(me.myx, cra(C_ATTY0 + g * E_GQA + p), S_KVBOOT);
            }
        }
        wait_ge(S_KVBOOT, E_GQA - 1);
    }

    // Resident b_in + W_in + compact AdaRMS table on R_OWNER (loaded ONCE at boot -> 0 AdaRMS DRAM reads in loop!)
    if (me.has(R_OWNER)) {
        cb_reserve_back(CB_TAB, 2);
        const uint32_t ab = get_write_ptr(CB_TAB);
        rdp(C_BIN, T16, me.owner_n, ab + 0 * T16);
        rdp(C_WIN, T16, me.owner_n, ab + 1 * T16);

        const uint32_t n_ada = (me.num_steps * E_ADA_VECS + 31u) >> 5;
        cb_reserve_back(CB_ADA_RAW, n_ada);
        const uint32_t aada = get_write_ptr(CB_ADA_RAW);
        for (uint32_t p = 0; p < n_ada; ++p) {
            rdp(C_ADA, T16, me.owner_n * E_ADA_TILES + p, aada + p * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_TAB, 2);
        cb_push_back(CB_ADA_RAW, n_ada);
    }

    // Resident b_out, W_out, noise, dim_mask on R_H0!
    if (me.has(R_H0)) {
        cb_reserve_back(CB_TAB, 1);
        rdp(C_BOUT, T16, 0, get_write_ptr(CB_TAB));
        cb_reserve_back(CB_W16, E_D);
        const uint32_t aw = get_write_ptr(CB_W16);
        for (uint32_t k = 0; k < E_D; ++k) {
            rdp(C_WOUT, T16, k, aw + k * T16);
        }
        cb_reserve_back(CB_PL, 2);
        const uint32_t ap = get_write_ptr(CB_PL);
        rdp(C_NOISE, T32, 0, ap + 0 * T32);
        rdp(C_DIMMASK, T32, 0, ap + 1 * T32);
        noc_async_read_barrier();
        cb_push_back(CB_TAB, 1);
        cb_push_back(CB_W16, E_D);
        cb_push_back(CB_PL, 2);
    }
}

// ------------------------------------------------------------------ H0
G05_OS void run_h0() {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t rstd_dst = cbase(CB_RSTD);
    const uint32_t rout = cbase(CB_ROUT);
    const uint32_t xt32 = cbase(CB_XT32);
    uint32_t gm = 0, qkv_g = 0, mlp_g = 0;

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // 1. Multicast Euler x_t (fp32) to 32 Owners
        cb_wait_front(CB_XT32, 1);
        wait_ge(S_XT_RDY, E_D * (s + 1));
        mcast_round(me.rown, xt32, xt32, T32, S_SRC0 + 0, S_XT_FLAG, s + 1);
        cb_pop_front(CB_XT32, 1);

        // 2. 49 RMS+AdaRMS rounds per step: m=0 (post-IN), m=1..48 (24 x [O, DOWN])
        for (uint32_t m = 0; m < 1 + 2 * E_L; ++m, ++gm) {
            cb_reserve_back(CB_STAT, E_D);
            wait_ge(S_X_ARR, E_D * (gm + 1));
            cb_push_back(CB_STAT, E_D);

            cb_wait_front(CB_ROUT, 1);
            mcast_round(me.rown, rout, rstd_dst, T32, S_SRC0 + 1, S_R_FLAG, gm + 1);
            cb_pop_front(CB_ROUT, 1);

            if (m < 2 * E_L) {
                wait_ge(S_XN_ARR, E_D * (gm + 1));
                if ((m & 1u) == 0u) {
                    ++qkv_g;
                    wait_ge(S_QKV_RDY, 80 * qkv_g);
                    mcast_round(me.rqkv, in0, in0, E_D * T8, S_SRC0 + 2, S_QKV_FLAG, qkv_g);
                } else {
                    ++mlp_g;
                    wait_ge(S_MLP_RDY, 64 * mlp_g);
                    mcast_round(me.rmlp, in0, in0, E_D * T8, S_SRC0 + 3, S_MLP_FLAG, mlp_g);
                }
            } else {
                // Final norm -> hand CB_IN0 to H0 TRISC for K_OUT + Euler update!
                cb_reserve_back(CB_IN0, E_D);
                wait_ge(S_XN_ARR, E_D * (gm + 1));
                cb_push_back(CB_IN0, E_D);
            }
        }
    }

    // Write final denoised x_N to DRAM C_OUT!
    cb_wait_front(CB_ROUT, 1);
    wrp(C_OUT, T32, 0, get_read_ptr(CB_ROUT));
    noc_async_write_barrier();
    cb_pop_front(CB_ROUT, 1);
}

// ------------------------------------------------------------------ H1
G05_OS void run_h1() {
    const uint32_t ctx = cbase(CB_CTX);
    const uint32_t ngen = me.num_steps * E_L;
    for (uint32_t g = 0; g < ngen; ++g) {
        wait_ge(S_CTX_ARR, E_HQ * (g + 1));
        wait_ge(S_CTX_RDY, E_D * (g + 1));
        mcast_round(me.rown, ctx, ctx, E_NQ * T8, S_SRC0 + 0, S_CTX_FLAG, g + 1);
    }
}

// ------------------------------------------------------------------ Shared Owner norm helper
FORCE_INLINE void owner_ship_x_recv_rstd_ship_xn(uint32_t& gm) {
    ++gm;
    // 1. Ship bfp8 x[n] -> H0 CB_STAT[n] (2x less NoC traffic!)
    cb_wait_front(CB_H, 1);
    cb_reserve_back(CB_RSTD, 1);
    write_to(get_read_ptr(CB_H), me.h0x, me.h0y, me.h0_stat_addr + me.owner_n * T8, T8);
    noc_async_write_barrier();
    inc_at(me.h0x, me.h0y, S_X_ARR);
    cb_pop_front(CB_H, 1);

    // 2. Receive fp32 rstd from H0 -> TRISC computes AdaRMS xn[n]
    wait_ge(S_R_FLAG, gm);
    cb_push_back(CB_RSTD, 1);

    // 3. Ship bfp8 xn[n] -> H0 CB_IN0[n]
    cb_wait_front(CB_H, 1);
    write_to(get_read_ptr(CB_H), me.h0x, me.h0y, cbase(CB_IN0) + me.owner_n * T8, T8);
    noc_async_write_barrier();
    inc_at(me.h0x, me.h0y, S_XN_ARR);
    cb_pop_front(CB_H, 1);
}

// ------------------------------------------------------------------ Owner-only (x=8..10, y=0..7)
G05_OS void run_owner_only() {
    uint32_t gm = 0, g = 0;
    for (uint32_t s = 0; s < me.num_steps; ++s) {
        cb_reserve_back(CB_XT32, 1);
        inc_at(me.h0x, me.h0y, S_XT_RDY);
        wait_ge(S_XT_FLAG, s + 1);
        cb_push_back(CB_XT32, 1);
        owner_ship_x_recv_rstd_ship_xn(gm);

        for (uint32_t l = 0; l < E_L; ++l, ++g) {
            cb_reserve_back(CB_CTX, E_NQ);
            inc_at(me.h1x, me.h1y, S_CTX_RDY);
            wait_ge(S_CTX_FLAG, g + 1);
            cb_push_back(CB_CTX, E_NQ);
            owner_ship_x_recv_rstd_ship_xn(gm);

            cb_reserve_back(CB_RED, 8);
            wait_ge(S_RED_ARR, 8 * (g + 1));
            cb_push_back(CB_RED, 8);
            owner_ship_x_recv_rstd_ship_xn(gm);
        }
    }
}

// ------------------------------------------------------------------ KV-only (x=0..7, y=8..9)
G05_OS void run_kv_only() {
    const uint32_t ngen = me.num_steps * E_L;
    const uint32_t q_base = cbase(CB_Q);
    for (uint32_t g = 0; g < ngen; ++g) {
        cb_reserve_back(CB_IN0, E_D);
        inc_at(me.h0x, me.h0y, S_QKV_RDY);
        wait_ge(S_QKV_FLAG, g + 1);
        cb_push_back(CB_IN0, E_D);

        cb_wait_front(CB_QKVO, 2);
        const uint32_t l1 = get_read_ptr(CB_QKVO);
        if (me.has(R_KNORM)) {
            // Leader (0, 8+g): copy own K[0] & V[0] into local CB_Q, wait 7 peers, trigger K-Norm!
            cb_reserve_back(CB_Q, 16);
            write_to(l1 + 0 * T16, me.myx, me.myy, q_base + 0 * T16, T16);
            write_to(l1 + 1 * T16, me.myx, me.myy, q_base + 8 * T16, T16);
            noc_async_write_barrier();
            cb_pop_front(CB_QKVO, 2);
            wait_ge(S_QG_ARR, 7 * (g + 1));
            cb_push_back(CB_Q, 16);

            // Wait for K_norm[0..7] in CB_KSV -> 1D col mcast K_norm + V_self to 4 R_ATTN cores!
            cb_wait_front(CB_KSV, E_HD);
            noc_async_write_multicast(
                get_read_ptr(CB_KSV),
                mcast_addr(me.kvcol.x0, me.kvcol.y0, me.kvcol.x1, me.kvcol.y1, cbase(CB_KSV)),
                E_HD * T16, E_GQA, false);
            mcast_unlinked(
                me.kvcol, q_base + 8 * T16, cbase(CB_KSV) + 8 * T16, E_HD * T16, S_SRC0 + 0, S_KSV_FLAG, g + 1);
            cb_pop_front(CB_KSV, E_HD);
        } else {
            // Remote (1..7, 8+g): send K[d] & V[d] to leader (0, 8+g)!
            write_to(l1 + 0 * T16, me.rlx, me.rly, q_base + me.dtile * T16, T16);
            write_to(l1 + 1 * T16, me.rlx, me.rly, q_base + (8 + me.dtile) * T16, T16);
            noc_async_write_barrier();
            inc_at(me.rlx, me.rly, S_QG_ARR);
            cb_pop_front(CB_QKVO, 2);
        }
    }
}

// ------------------------------------------------------------------ MLP cores (x=0..7, y=0..7; x=0 has R_ATTN|R_ROWLEAD; x=7 has R_OWNER!)
G05_OS void run_mlp_core() {
    const bool is_owner = me.has(R_OWNER);
    const bool is_attn = me.has(R_ATTN);
    const bool is_rl = me.has(R_ROWLEAD);
    const uint32_t q_base = cbase(CB_Q);
    const uint32_t hg_base = cbase(CB_HG);
    uint32_t gm = 0, g = 0;

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        if (is_owner) {
            cb_reserve_back(CB_XT32, 1);
            inc_at(me.h0x, me.h0y, S_XT_RDY);
            wait_ge(S_XT_FLAG, s + 1);
            cb_push_back(CB_XT32, 1);
            owner_ship_x_recv_rstd_ship_xn(gm);
        }

        for (uint32_t l = 0; l < E_L; ++l, ++g) {
            // 1. QKV (Q + Gate)
            cb_reserve_back(CB_IN0, E_D);
            inc_at(me.h0x, me.h0y, S_QKV_RDY);
            wait_ge(S_QKV_FLAG, g + 1);
            cb_push_back(CB_IN0, E_D);

            cb_wait_front(CB_QKVO, 2);
            const uint32_t qk_base = cbase(CB_QKVO);
            const uint32_t lq0 = get_read_ptr(CB_QKVO);
            const uint32_t lq1 = (lq0 == qk_base) ? (qk_base + T16) : qk_base;
            if (is_attn) {
                cb_reserve_back(CB_Q, 16);
                write_to(lq0, me.myx, me.myy, q_base + 0 * T16, T16);
                write_to(lq1, me.myx, me.myy, q_base + 8 * T16, T16);
                noc_async_write_barrier();
                cb_pop_front(CB_QKVO, 1);
                cb_pop_front(CB_QKVO, 1);
                wait_ge(S_QG_ARR, 7 * (g + 1));
                cb_push_back(CB_Q, 16);

                // Wait for K_self|V_self from (0, 8+att_g)
                cb_reserve_back(CB_KSV, 16);
                wait_ge(S_KSV_FLAG, g + 1);
                cb_push_back(CB_KSV, 16);

                // Ship ctx[h, 0..7] -> H1 CB_CTX
                cb_wait_front(CB_CTXO, E_HD);
                write_to(get_read_ptr(CB_CTXO), me.h1x, me.h1y, me.h1_ctx_addr + me.head * E_HD * T8, E_HD * T8);
                noc_async_write_barrier();
                inc_at(me.h1x, me.h1y, S_CTX_ARR);
                cb_pop_front(CB_CTXO, E_HD);
            } else {
                write_to(lq0, me.rlx, me.rly, q_base + me.dtile * T16, T16);
                write_to(lq1, me.rlx, me.rly, q_base + (8 + me.dtile) * T16, T16);
                noc_async_write_barrier();
                inc_at(me.rlx, me.rly, S_QG_ARR);
                cb_pop_front(CB_QKVO, 1);
                cb_pop_front(CB_QKVO, 1);
            }

            // 2. O (if x==7 R_OWNER)
            if (is_owner) {
                cb_reserve_back(CB_CTX, E_NQ);
                inc_at(me.h1x, me.h1y, S_CTX_RDY);
                wait_ge(S_CTX_FLAG, g + 1);
                cb_push_back(CB_CTX, E_NQ);
                owner_ship_x_recv_rstd_ship_xn(gm);
            }

            // 3. MLP GU
            cb_reserve_back(CB_IN0, E_D);
            inc_at(me.h0x, me.h0y, S_MLP_RDY);
            wait_ge(S_MLP_FLAG, g + 1);
            cb_push_back(CB_IN0, E_D);

            cb_wait_front(CB_H, 2);
            const uint32_t h_base = cbase(CB_H);
            const uint32_t lh0 = get_read_ptr(CB_H);
            const uint32_t lh1 = (lh0 == h_base) ? (h_base + T8) : h_base;
            if (is_rl) {
                cb_reserve_back(CB_HG, 16);
                write_to(lh0, me.myx, me.myy, hg_base, T8);
                write_to(lh1, me.myx, me.myy, hg_base + T8, T8);
                noc_async_write_barrier();
                cb_pop_front(CB_H, 1);
                cb_pop_front(CB_H, 1);
                wait_ge(S_H_ARR, 7 * (g + 1));
                wait_ge(S_H_RDY, 7 * (g + 1));
                mcast_round(me.row, hg_base, hg_base, 16 * T8, S_SRC0 + 1, S_H_FLAG, g + 1);
                cb_push_back(CB_HG, 16);
            } else {
                write_to(lh0, me.rlx, me.rly, hg_base + (2 * me.ng + 0) * T8, T8);
                write_to(lh1, me.rlx, me.rly, hg_base + (2 * me.ng + 1) * T8, T8);
                noc_async_write_barrier();
                inc_at(me.rlx, me.rly, S_H_ARR);
                cb_pop_front(CB_H, 1);
                cb_pop_front(CB_H, 1);

                cb_reserve_back(CB_HG, 16);
                inc_at(me.rlx, me.rly, S_H_RDY);
                wait_ge(S_H_FLAG, g + 1);
                cb_push_back(CB_HG, 16);
            }

            // 4. MLP DOWN partials (bfp8 -> 2x less NoC traffic!) -> 4 Owners
            cb_wait_front(CB_DP, 4);
            const uint32_t ldp = get_read_ptr(CB_DP);
            for (uint32_t i = 0; i < 4; ++i) {
                write_to(ldp + i * T8, me.ox[i], me.oy[i], me.owner_red_addr + me.kg * T8, T8);
            }
            noc_async_write_barrier();
            for (uint32_t i = 0; i < 4; ++i) {
                inc_at(me.ox[i], me.oy[i], S_RED_ARR);
            }
            cb_pop_front(CB_DP, 4);

            // 5. DOWN_REDUCE (if x==7 R_OWNER)
            if (is_owner) {
                cb_reserve_back(CB_RED, 8);
                wait_ge(S_RED_ARR, 8 * (g + 1));
                cb_push_back(CB_RED, 8);
                owner_ship_x_recv_rstd_ship_xn(gm);
            }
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
    } else if (me.has(R_MLP)) {
        run_mlp_core();
    } else if (me.has(R_OWNER)) {
        run_owner_only();
    } else if (me.has(R_QKV_KV)) {
        run_kv_only();
    }
    noc_async_full_barrier();
}
