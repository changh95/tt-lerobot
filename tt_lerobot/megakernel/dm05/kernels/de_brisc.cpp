// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (DM05_EXPERT) BRISC (NoC 1): zero-global-barrier 64-core dataflow exchanges + overlapped bfp8 KV prefetch!
#include "api/dataflow/dataflow_api.h"
#include "de_defs.hpp"

using namespace dm05;
using namespace de;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t RT = get_compile_time_arg_val(CT_RT);
constexpr uint32_t MAX_CHT = get_compile_time_arg_val(CT_MAX_CHT);
constexpr uint32_t IN0_CAP = RT * E_D;
constexpr uint32_t KV_CAP = 2 * MAX_CHT * E_HD;
constexpr uint32_t RED_CAP = 8 * RT;
constexpr uint32_t RSTD_PER_STEP = 1 + 4 * E_L;  // 137

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();
FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
DM_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, bdram(arg, z), l1);
}
DM_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
FORCE_INLINE void wait_all(uint32_t w0, uint32_t n, uint32_t v) {
    for (uint32_t i = 0; i < n; ++i) {
        wait_ge(w0 + i, v);
    }
}
FORCE_INLINE void write_to(uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t bytes) {
    noc_async_write(src, get_noc_addr(x, y, dst), bytes);
}
// Ordered unicast write + 4-byte flag write on same NoC VC: zero write barrier, zero atomic barrier!
DM_NOINL void unicast_flag(uint32_t dx, uint32_t dy, uint32_t src, uint32_t dst, uint32_t bytes,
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

// Expand 64B (32 bf16 values) into row 0 of a 32x32 bf16 tile (Face 0 row 0 + Face 1 row 0) for BroadcastType::ROW!
FORCE_INLINE void expand_row0(uint32_t src64, uint32_t dst_tile) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src64);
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

// Linked multicast EXCLUDING sender (sender outside r or already holds data locally)
FORCE_INLINE void mcast_round(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flag_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n);
    noc_async_writes_flushed();
}

// Linked multicast INCLUDING sender (loopback_src, used when sender is inside r and src != dst!)
FORCE_INLINE void mcast_loopback(
    const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_w, uint32_t flag_w, uint32_t val) {
    if (bytes) {
        noc_async_write_multicast_loopback_src(src, mcast_addr(r.x0, r.y0, r.x1, r.y1, dst), bytes, r.n, true);
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast_loopback_src(s_addr(src_w), mcast_addr(r.x0, r.y0, r.x1, r.y1, s_addr(flag_w)), r.n);
    noc_async_writes_flushed();
}

struct Me {
    uint32_t role, x, y, qkv_d, qkv_h, att_g, att_c, kt0, chn, npre;
    uint32_t qklx, qkly, kvpx, kvpy, ksv0x, ksv0y, ksv1x, ksv1y, op1x, op1y;
    uint32_t owner_n, phubx, phuby, phub_slot, rlx, rly;
    uint32_t ox[4], oy[4];
    uint32_t h0x, h0y, h1x, h1y, h2x, h2y;
    Rect qkrow, qkrow_others, mrow, rcomp, rop0, rown, rall;
    uint32_t num_steps, ngen;
    uint32_t mod_base, evec_base;
    bool has(uint32_t b) const { return (role & b) != 0; }
};

Me me;
bool kv_pending = false;
uint32_t kv_n = 0;

DM_OS void load_args() {
    me.role = rta(A_ROLE);
    me.x = rta(A_X);
    me.y = rta(A_Y);
    me.qkv_d = rta(A_QKV_D);
    me.qkv_h = rta(A_QKV_H);
    me.att_g = rta(A_ATT_G);
    me.att_c = rta(A_ATT_C);
    me.kt0 = rta(A_KT0);
    me.chn = rta(A_CHN);
    me.npre = rta(A_NPRE);
    me.qklx = rta(A_QKLEAD_X);
    me.qkly = rta(A_QKLEAD_Y);
    me.qkrow = {rta(A_QKROW_X0), rta(A_QKROW_Y0), rta(A_QKROW_X1), rta(A_QKROW_Y1), 4};
    // qkrow_others is (lead_x + 1 .. lead_x + 3, y), stored in mrow? No, compute from qkrow:
    // Actually qkrow covers all 4 cores (0..3 or 4..7); non-leaders excl sender = 3 dests using noc_async_write_multicast!
    me.qkrow_others = {rta(A_QKROW_X0), rta(A_QKROW_Y0), rta(A_QKROW_X1), rta(A_QKROW_Y1), 3};
    me.kvpx = rta(A_KVPEER_X);
    me.kvpy = rta(A_KVPEER_Y);
    me.ksv0x = rta(A_KSV0_X);
    me.ksv0y = rta(A_KSV0_Y);
    me.ksv1x = rta(A_KSV1_X);
    me.ksv1y = rta(A_KSV1_Y);
    me.op1x = rta(A_OP1_X);
    me.op1y = rta(A_OP1_Y);
    me.owner_n = rta(A_OWNER_N);
    me.phubx = rta(A_PHUB_X);
    me.phuby = rta(A_PHUB_Y);
    me.phub_slot = rta(A_PHUB_SLOT);
    me.rlx = rta(A_ROWL_X);
    me.rly = rta(A_ROWL_Y);
    me.mrow = {rta(A_MROW_X0), rta(A_MROW_Y0), rta(A_MROW_X1), rta(A_MROW_Y1), 7};
    for (uint32_t i = 0; i < 4; ++i) {
        me.ox[i] = rta(A_OWNX0 + i);
        me.oy[i] = rta(A_OWNY0 + i);
    }
    me.h0x = cra(C_H0_X);
    me.h0y = cra(C_H0_Y);
    me.h1x = cra(C_H1_X);
    me.h1y = cra(C_H1_Y);
    me.h2x = cra(C_H2_X);
    me.h2y = cra(C_H2_Y);
    me.rcomp = {cra(C_RCOMP_X0), cra(C_RCOMP_X0 + 1), cra(C_RCOMP_X0 + 2), cra(C_RCOMP_X0 + 3), 64};
    me.rop0 = {cra(C_ROP0_X0), cra(C_ROP0_X0 + 1), cra(C_ROP0_X0 + 2), cra(C_ROP0_X0 + 3), 32};
    me.rown = {cra(C_ROWN_X0), cra(C_ROWN_X0 + 1), cra(C_ROWN_X0 + 2), cra(C_ROWN_X0 + 3), 32};
    me.rall = {cra(C_RALL_X0), cra(C_RALL_X0 + 1), cra(C_RALL_X0 + 2), cra(C_RALL_X0 + 3), NCORES - 1};
    me.mod_base = cbase(CB_SYNC) + SYNC_BYTES;
    me.evec_base = me.mod_base + MOD_MAX_BYTES;
}

// ------------------------------------------------------------------ Overlapped bfp8 KV prefetch with GQA 2:1 dedup
void prefetch_kv(uint32_t g) {
    if (!me.has(R_Q) || me.npre == 0 || g >= me.ngen) {
        return;
    }
    cb_reserve_back(CB_KV, KV_CAP);
    ++kv_n;
    if (!me.has(R_KVREAD)) {
        inc_at(me.kvpx, me.kvpy, S_KV_RDY);
        kv_pending = true;
        return;
    }
    const uint32_t l = g % E_L;
    const uint32_t kv_layer_off = l * MAX_PT * E_NKV;
    const uint32_t dst = cbase(CB_KV);
    const uint32_t npre = me.npre;
    const uint32_t v_base = npre * E_HD;
    const auto ka = bdram(C_K_ALL, T8);
    const auto va = bdram(C_V_ALL, T8);
    // Store K in [d, i] layout for ONE ct=npre, rt=1, k_steps=8 ROW_MOP Q@K^T; V in [i, d] for ct=8 P@V!
    for (uint32_t i = 0; i < npre; ++i) {
        const uint32_t kt = me.kt0 + i;
        for (uint32_t d = 0; d < E_HD; ++d) {
            const uint32_t pg = kv_layer_off + kt * E_NKV + me.att_g * E_HD + d;
            noc_async_read_page(pg, ka, dst + (d * npre + i) * T8);
            noc_async_read_page(pg, va, dst + (v_base + i * E_HD + d) * T8);
        }
    }
    kv_pending = true;
}

void land_kv() {
    if (!kv_pending) {
        return;
    }
    if (me.has(R_KVREAD)) {
        noc_async_read_barrier();
        wait_ge(S_KV_RDY, kv_n);
        const uint32_t dst = cbase(CB_KV);
        const uint32_t bytes = 2 * me.npre * E_HD * T8;
        unicast_flag(me.kvpx, me.kvpy, dst, dst, bytes, S_KV_FLAG, kv_n);
    } else {
        wait_ge(S_KV_FLAG, kv_n);
    }
    cb_push_back(CB_KV, KV_CAP);
    kv_pending = false;
}

DM_OS void boot_and_prologue() {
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
    me.ngen = me.num_steps * E_L;
    cb_push_back(CB_CTRL, 1);

    const bool computes = me.has(R_COMPUTE | R_PHUB | R_H0);
    if (computes) {
        cb_reserve_back(CB_CONST, CST_N_BASE);
        const uint32_t a = get_write_ptr(CB_CONST);
        for (uint32_t i = 0; i < CST_N_BASE; ++i) {
            rdp(C_CONST, T16, i, a + i * T16);
        }
    }

    // Resident RoPE tables [sl(4*RT) | fu(4*RT)] + compact EVEC on R_Q & R_K
    if (me.has(R_Q | R_K)) {
        cb_reserve_back(CB_TAB, 8 * RT);
        const uint32_t a = get_write_ptr(CB_TAB);
        const uint32_t d = me.qkv_d;
        for (uint32_t r = 0; r < RT; ++r) {
            rdp(C_COS_SL, T16, r * E_HD + d, a + (4 * r + 0) * T16);
            rdp(C_COS_SL, T16, r * E_HD + d + 4, a + (4 * r + 1) * T16);
            rdp(C_SIN_SL, T16, r * E_HD + d, a + (4 * r + 2) * T16);
            rdp(C_SIN_SL, T16, r * E_HD + d + 4, a + (4 * r + 3) * T16);
            rdp(C_COS_FU, T16, r * E_HD + d, a + (4 * RT + 4 * r + 0) * T16);
            rdp(C_COS_FU, T16, r * E_HD + d + 4, a + (4 * RT + 4 * r + 1) * T16);
            rdp(C_SIN_FU, T16, r * E_HD + d, a + (4 * RT + 4 * r + 2) * T16);
            rdp(C_SIN_FU, T16, r * E_HD + d + 4, a + (4 * RT + 4 * r + 3) * T16);
        }
        const uint32_t evec_row = (me.has(R_K) ? 4u : 0u) + d;
        rdp(C_EVEC_COMP, EVEC_BYTES, evec_row, me.evec_base);
    }

    // Resident chunk attention masks on R_Q
    if (me.has(R_Q)) {
        cb_reserve_back(CB_MSK, MAX_CHT * RT);
        const uint32_t am = get_write_ptr(CB_MSK);
        for (uint32_t r = 0; r < RT; ++r) {
            for (uint32_t i = 0; i < me.chn; ++i) {
                const uint32_t kt = me.kt0 + i;
                if (kt < PT) {
                    rdp(C_PMASK, T16, kt, am + (r * MAX_CHT + i) * T16);
                } else {
                    rdp(C_SMASK, T16, r * RT + (kt - PT), am + (r * MAX_CHT + i) * T16);
                }
            }
        }
    }

    // Resident W_in/b_in + compact MOD_TAB for all num_steps on R_OWNER
    if (me.has(R_OWNER)) {
        cb_reserve_back(CB_BIAS, 2);
        const uint32_t ab = get_write_ptr(CB_BIAS);
        rdp(C_WIN, T16, me.owner_n, ab);
        rdp(C_BIN, T16, me.owner_n, ab + T16);
        const auto macc = bdram(C_MOD_COMP, MOD_STEP_BYTES);
        for (uint32_t s = 0; s < me.num_steps; ++s) {
            noc_async_read_page(me.owner_n * MAX_STEPS + s, macc, me.mod_base + s * MOD_STEP_BYTES);
        }
    }

    // Resident W_out(32) + b_out(1) + initial noise (via UnpackToDestFp32 CB_RSTD!) on R_H0
    if (me.has(R_H0)) {
        cb_reserve_back(CB_BIAS, 33);
        const uint32_t ab = get_write_ptr(CB_BIAS);
        for (uint32_t k = 0; k < E_D; ++k) {
            rdp(C_WOUT, T16, k, ab + k * T16);
        }
        rdp(C_BOUT, T16, 0, ab + E_D * T16);
        cb_reserve_back(CB_RSTD, RT);
        const uint32_t an = cbase(CB_RSTD);
        for (uint32_t r = 0; r < RT; ++r) {
            rdp(C_NOISE, T32, r, an + r * T32);
        }
    }

    noc_async_read_barrier();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    if (computes) {
        cb_push_back(CB_CONST, CST_N_BASE);
    }
    if (me.has(R_Q | R_K)) {
        cb_push_back(CB_TAB, 8 * RT);
    }
    if (me.has(R_Q)) {
        cb_push_back(CB_MSK, MAX_CHT * RT);
        prefetch_kv(0);
    }
    if (me.has(R_OWNER)) {
        cb_push_back(CB_BIAS, 2);
    }
    if (me.has(R_H0)) {
        cb_push_back(CB_BIAS, 33);
        cb_push_back(CB_RSTD, RT);
    }
}

// ------------------------------------------------------------------ Hub H0
DM_OS void run_h0() {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t rstd_dst = cbase(CB_RSTD);
    const uint32_t mod_dst = cbase(CB_MOD);
    uint32_t st_n = 0, xn_arr_n = 0, xn_mcast_n = 0;
#ifdef DE_PROF
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(me.mod_base);
    uint32_t pi = 0;
    auto stp = [&](bool on) {
        if (on && pi < 256) {
            prof[pi++] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        }
    };
#else
    auto stp = [&](bool) {};
#endif

    auto do_rstd = [&](bool on = false) {
        ++st_n;
        wait_all(S_ST0, 4, st_n);
        stp(on);
        land(CB_RED, RED_CAP);
        cb_wait_front(CB_STO, RT);
#ifdef DE_DBG
        if (st_n <= 256) {
            invalidate_l1_cache();
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(me.mod_base)[st_n - 1] =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_STO))[0];
        }
#endif
        mcast_round(me.rown, get_read_ptr(CB_STO), rstd_dst, RT * T32, S_SRC0 + 1, S_R_FLAG, st_n);
        stp(on);
        cb_pop_front(CB_STO, RT);
    };

    auto do_xn_mcast = [&](bool on = false) {
        ++xn_arr_n;
        ++xn_mcast_n;
        wait_all(S_XN0, E_D, xn_arr_n);
        stp(on);
        wait_ge(S_XN_RDY, 64 * xn_mcast_n);
        mcast_round(me.rcomp, in0, in0, IN0_CAP * T8, S_SRC0 + 2, S_XN_FLAG, xn_mcast_n);
        stp(on);
    };

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // 1. Broadcast bf16(x_t) -> 32 Owners' CB_MOD
        cb_wait_front(CB_QKVO, 2 * RT);
        wait_ge(S_XT_RDY, E_D * (s + 1));
        mcast_round(me.rown, get_read_ptr(CB_QKVO), mod_dst, RT * T16, S_SRC0 + 0, S_XT_FLAG, s + 1);
        cb_pop_front(CB_QKVO, 2 * RT);

        // 2. r_in(0) -> XN_in(0)
        do_rstd(s == 1);
        do_xn_mcast(s == 1);

        // 3. 34 Gemma3-1B layers
        for (uint32_t l = 0; l < E_L; ++l) {
            const bool on = (s == 1 && l < 4);
            do_rstd(on);       // r_post_attn
            do_rstd(on);       // r_mlp
            do_xn_mcast(on);   // XN_mlp -> 64 compute cores
            do_rstd(on);       // r_post_mlp
            do_rstd(on);       // r_in(l+1) or r_fin
            if (l + 1 < E_L) {
                do_xn_mcast(on);  // XN_in(l+1) -> 64 compute cores
            } else {
                // H_fin -> local H0 TRISC K_OUT!
                ++xn_arr_n;
                wait_all(S_XN0, E_D, xn_arr_n);
                land(CB_IN0, IN0_CAP);
            }
        }
    }

    // Write final Euler x_t (fp32) -> C_OUT!
    cb_wait_front(CB_STO, RT);
    const uint32_t l32 = get_read_ptr(CB_STO);
#if defined(DE_DBG) || defined(DE_PROF)
    asm volatile("fence" ::: "memory");
    wrp(C_OUT, T32, 0, me.mod_base);
#else
    for (uint32_t r = 0; r < RT; ++r) {
        wrp(C_OUT, T32, r, l32 + r * T32);
    }
#endif
    noc_async_write_barrier();
    cb_pop_front(CB_STO, RT);
}

// ------------------------------------------------------------------ Hubs H1 & H2 (parallel 32-tile CTX halves!)
DM_OS void run_ctx_hub(const Rect& dst_rect) {
    const uint32_t in0 = cbase(CB_IN0);
    for (uint32_t g = 0; g < me.ngen; ++g) {
        wait_ge(S_CTX_ARR, 4 * RT * (g + 1));
        wait_ge(S_CTX_RDY, 32 * (g + 1));
        mcast_round(dst_rect, in0, in0, IN0_CAP * T8, S_SRC0 + 0, S_CTX_FLAG, g + 1);
    }
}

// ------------------------------------------------------------------ 4 Partial RMS Hubs (8 owners -> 1 tile -> H0)
DM_OS void run_phub() {
    const uint32_t total = me.num_steps * RSTD_PER_STEP;
    const uint32_t h0_dst = cbase(CB_RED) + me.phub_slot * RT * T32;
    for (uint32_t t = 0; t < total; ++t) {
        wait_all(S_ST0, 8, t + 1);
        land(CB_RED, RED_CAP);
        cb_wait_front(CB_STO, RT);
        unicast_flag(me.h0x, me.h0y, get_read_ptr(CB_STO), h0_dst, RT * T32, S_ST0 + me.phub_slot, t + 1);
        cb_pop_front(CB_STO, RT);
    }
}

// ------------------------------------------------------------------ 64 Compute Cores (x=0..7, y=0..7)
DM_OS void run_compute() {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t mod_l1 = cbase(CB_MOD);
    const uint32_t rstd_l1 = cbase(CB_RSTD);
    const uint32_t red_l1 = cbase(CB_RED);
    const uint32_t q_l1 = cbase(CB_Q);
    const uint32_t ksv_l1 = cbase(CB_KSV);
    const uint32_t hg_l1 = cbase(CB_HG);
    const uint32_t phub_dst = red_l1 + me.phub_slot * RT * T32;
    uint32_t sq_cnt = 0;
    uint32_t r_cnt = 0;
    uint32_t xn_ship_cnt = 0;
    uint32_t xn_cnt = 0;
    uint32_t g = 0;

    auto owner_ship_sq = [&]() {
        ++sq_cnt;
        cb_wait_front(CB_STO, RT);
        unicast_flag(me.phubx, me.phuby, get_read_ptr(CB_STO), phub_dst, RT * T32, S_ST0 + me.phub_slot, sq_cnt);
        cb_pop_front(CB_STO, RT);
    };

    auto owner_recv_rstd_mod1 = [&](uint32_t s, uint32_t vec_idx) {
        ++r_cnt;
        wait_ge(S_R_FLAG, r_cnt);
        cb_reserve_back(CB_MOD, 4);
        expand_row0(me.mod_base + s * MOD_STEP_BYTES + vec_idx * 64, mod_l1);
        cb_push_back(CB_MOD, 4);
        land(CB_RSTD, RT);
    };

    auto owner_recv_rstd_mod2 = [&](uint32_t s, uint32_t vec_idx0) {
        ++r_cnt;
        wait_ge(S_R_FLAG, r_cnt);
        cb_reserve_back(CB_MOD, 4);
        const uint32_t base = me.mod_base + s * MOD_STEP_BYTES + vec_idx0 * 64;
        expand_row0(base, mod_l1);
        expand_row0(base + 64, mod_l1 + T16);
        cb_push_back(CB_MOD, 4);
        land(CB_RSTD, RT);
    };

    auto owner_ship_xn = [&]() {
        ++xn_ship_cnt;
        cb_wait_front(CB_XS, RT);
        const uint32_t lxs = get_read_ptr(CB_XS);
        const uint32_t srcw = s_addr(S_SRC0 + 7);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = xn_ship_cnt;
        for (uint32_t r = 0; r < RT; ++r) {
            write_to(lxs + r * T8, me.h0x, me.h0y, in0 + (r * E_D + me.owner_n) * T8, T8);
        }
        noc_async_write(srcw, get_noc_addr(me.h0x, me.h0y, s_addr(S_XN0 + me.owner_n)), 4);
        noc_async_writes_flushed();
        cb_pop_front(CB_XS, RT);
    };

    auto recv_xn = [&]() {
        ++xn_cnt;
        cb_reserve_back(CB_IN0, IN0_CAP);
        inc_at(me.h0x, me.h0y, S_XN_RDY);
        wait_ge(S_XN_FLAG, xn_cnt);
        cb_push_back(CB_IN0, IN0_CAP);
    };

    for (uint32_t s = 0; s < me.num_steps; ++s) {
        // Phase 0: K_IN + r_in(0) + XN_in(0) on 32 Owners
        if (me.has(R_OWNER)) {
            cb_reserve_back(CB_MOD, 4);
            inc_at(me.h0x, me.h0y, S_XT_RDY);
            wait_ge(S_XT_FLAG, s + 1);
            cb_push_back(CB_MOD, 4);
            owner_ship_sq();
            owner_recv_rstd_mod2(s, 0);  // layer 0: s1_in, sh_in
            owner_ship_xn();
        }

        for (uint32_t l = 0; l < E_L; ++l, ++g) {
            // Phase 1: Receive XN_in(l) on all 64 compute cores
            recv_xn();

            // Phase 2: K_QKV QK-Norm & Q/K/V exchange
            if (me.has(R_Q | R_K)) {
                cb_wait_front(CB_STO, RT);
                unicast_flag(me.qklx, me.qkly, get_read_ptr(CB_STO), red_l1 + me.qkv_d * RT * T32, RT * T32,
                             S_QK0 + me.qkv_d, g + 1);
                cb_pop_front(CB_STO, RT);

                if (me.has(R_QLEAD | R_KLEAD)) {
                    wait_all(S_QK0, 4, g + 1);
                    land(CB_RED, RED_CAP);
                    cb_wait_front(CB_STO, RT);
                    wait_ge(S_QKR_RDY, 3 * (g + 1));
                    mcast_loopback(me.qkrow, get_read_ptr(CB_STO), rstd_l1, RT * T32, S_SRC0 + 0, S_QKR_FLAG, g + 1);
                    cb_pop_front(CB_STO, RT);
                } else {
                    inc_at(me.qklx, me.qkly, S_QKR_RDY);
                }
                wait_ge(S_QKR_FLAG, g + 1);
                cb_reserve_back(CB_MOD, 4);
                const uint32_t ev = me.evec_base + l * 128;
                expand_row0(ev, mod_l1);
                expand_row0(ev + 64, mod_l1 + T16);
                cb_push_back(CB_MOD, 4);
                land(CB_RSTD, RT);
            }

            if (me.has(R_Q)) {
                cb_wait_front(CB_QKVO, 2 * RT);
                const uint32_t lq = get_read_ptr(CB_QKVO);
                const uint32_t srcw = s_addr(S_SRC0 + 7);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = g + 1;
                for (uint32_t r = 0; r < RT; ++r) {
                    write_to(lq + (2 * r + 0) * T16, me.qklx, me.qkly, q_l1 + (r * E_HD + me.qkv_d) * T16, T16);
                    write_to(lq + (2 * r + 1) * T16, me.qklx, me.qkly, q_l1 + (r * E_HD + me.qkv_d + 4) * T16, T16);
                }
                noc_async_write(srcw, get_noc_addr(me.qklx, me.qkly, s_addr(S_Q0 + me.qkv_d)), 4);
                noc_async_writes_flushed();
                cb_pop_front(CB_QKVO, 2 * RT);

                if (me.has(R_QLEAD)) {
                    wait_all(S_Q0, 4, g + 1);
                    wait_ge(S_Q_RDY, 3 * (g + 1));
                    mcast_round(me.qkrow_others, q_l1, q_l1, E_HD * RT * T16, S_SRC0 + 1, S_Q_FLAG, g + 1);
                    land(CB_Q, E_HD * RT);
                } else {
                    cb_reserve_back(CB_Q, E_HD * RT);
                    inc_at(me.qklx, me.qkly, S_Q_RDY);
                    wait_ge(S_Q_FLAG, g + 1);
                    cb_push_back(CB_Q, E_HD * RT);
                }
            } else if (me.has(R_K)) {
                cb_wait_front(CB_QKVO, 2 * RT);
                const uint32_t lk = get_read_ptr(CB_QKVO);
                for (uint32_t r = 0; r < RT; ++r) {
                    const uint32_t off0 = (r * E_HD + me.qkv_d) * T16;
                    const uint32_t off1 = (r * E_HD + me.qkv_d + 4) * T16;
                    write_to(lk + (2 * r + 0) * T16, me.ksv0x, me.ksv0y, ksv_l1 + off0, T16);
                    write_to(lk + (2 * r + 1) * T16, me.ksv0x, me.ksv0y, ksv_l1 + off1, T16);
                    write_to(lk + (2 * r + 0) * T16, me.ksv1x, me.ksv1y, ksv_l1 + off0, T16);
                    write_to(lk + (2 * r + 1) * T16, me.ksv1x, me.ksv1y, ksv_l1 + off1, T16);
                }
                noc_async_write_barrier();
                inc_at(me.ksv0x, me.ksv0y, S_KSV_ARR);
                inc_at(me.ksv1x, me.ksv1y, S_KSV_ARR);
                cb_pop_front(CB_QKVO, 2 * RT);
            } else {  // R_V
                cb_wait_front(CB_QKVO, 2 * RT);
                const uint32_t lv = get_read_ptr(CB_QKVO);
                for (uint32_t r = 0; r < RT; ++r) {
                    const uint32_t off0 = ((RT + r) * E_HD + me.qkv_d) * T16;
                    const uint32_t off1 = ((RT + r) * E_HD + me.qkv_d + 4) * T16;
                    write_to(lv + (2 * r + 0) * T16, me.ksv0x, me.ksv0y, ksv_l1 + off0, T16);
                    write_to(lv + (2 * r + 1) * T16, me.ksv0x, me.ksv0y, ksv_l1 + off1, T16);
                    write_to(lv + (2 * r + 0) * T16, me.ksv1x, me.ksv1y, ksv_l1 + off0, T16);
                    write_to(lv + (2 * r + 1) * T16, me.ksv1x, me.ksv1y, ksv_l1 + off1, T16);
                }
                noc_async_write_barrier();
                inc_at(me.ksv0x, me.ksv0y, S_KSV_ARR);
                inc_at(me.ksv1x, me.ksv1y, S_KSV_ARR);
                cb_pop_front(CB_QKVO, 2 * RT);
            }

            // Phase 3: K_ATTN on R_Q (== R_UNIT)
            if (me.has(R_Q)) {
                land_kv();
                if (me.has(R_LASTCH)) {
                    wait_ge(S_KSV_ARR, 8 * (g + 1));
                    land(CB_KSV, 2 * E_HD * RT);
                }
                for (uint32_t r = 0; r < RT; ++r) {
                    if (!me.has(R_QLEAD)) {
                        if constexpr (RT > 1) {
                            if (r > 0) {
                                wait_ge(S_PRT_FLAG, g * (RT - 1) + r);
                            }
                        }
                        const uint32_t slot = me.att_c - 1;
                        cb_wait_front(CB_QKVO, 2 * RT);  // m at tile 0
                        cb_wait_front(CB_OP, E_HD);
                        cb_wait_front(CB_PL, 1);
                        const uint32_t srcw = s_addr(S_SRC0 + 7);
                        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = g * RT + r + 1;
                        write_to(get_read_ptr(CB_OP), me.qklx, me.qkly, cbase(CB_PART) + slot * E_HD * T16, E_HD * T16);
                        write_to(get_read_ptr(CB_QKVO), me.qklx, me.qkly, cbase(CB_PM) + slot * T16, T16);
                        write_to(get_read_ptr(CB_PL), me.qklx, me.qkly, cbase(CB_PL_IN) + slot * T32, T32);
                        noc_async_write(srcw, get_noc_addr(me.qklx, me.qkly, s_addr(S_PT0 + slot)), 4);
                        noc_async_writes_flushed();
                        cb_pop_front(CB_QKVO, 2 * RT);
                        cb_pop_front(CB_OP, E_HD);
                        cb_pop_front(CB_PL, 1);
                    } else {
                        cb_reserve_back(CB_PART, 3 * E_HD);
                        cb_reserve_back(CB_PM, 3);
                        cb_reserve_back(CB_PL_IN, 3);
                        if constexpr (RT > 1) {
                            if (r > 0) {
                                mcast_round(me.qkrow_others, 0, 0, 0, S_SRC0 + 2, S_PRT_FLAG, g * (RT - 1) + r);
                            }
                        }
                        wait_all(S_PT0, 3, g * RT + r + 1);
                        cb_push_back(CB_PART, 3 * E_HD);
                        cb_push_back(CB_PM, 3);
                        cb_push_back(CB_PL_IN, 3);

                        cb_wait_front(CB_CTXO, E_HD);
                        const bool hi = (me.qkv_h >= 4);
                        const uint32_t hx = hi ? me.h2x : me.h1x;
                        const uint32_t hy = hi ? me.h2y : me.h1y;
                        const uint32_t h_loc = hi ? (me.qkv_h - 4) : me.qkv_h;
                        write_to(
                            get_read_ptr(CB_CTXO), hx, hy, in0 + (r * 32 + h_loc * E_HD) * T8, E_HD * T8);
                        noc_async_write_barrier();
                        inc_at(hx, hy, S_CTX_ARR);
                        cb_pop_front(CB_CTXO, E_HD);
                    }
                }
            }

            // Phase 4: K_O (64-core 2-way K-split) + post_attn + pre_mlp AdaRMSNorm
            if (me.has(R_Q)) {  // R_O_P0
                cb_reserve_back(CB_IN0, IN0_CAP);
                inc_at(me.h1x, me.h1y, S_CTX_RDY);
                wait_ge(S_CTX_FLAG, g + 1);
                cb_push_back(CB_IN0, IN0_CAP);

                // Overlap layer g+1 KV DRAM prefetch with K_O + post_attn + MLP!
                prefetch_kv(g + 1);

                cb_wait_front(CB_STO, RT);
                unicast_flag(me.op1x, me.op1y, get_read_ptr(CB_STO), red_l1, RT * T32, S_OPART_ARR, g + 1);
                cb_pop_front(CB_STO, RT);
            } else {  // R_OWNER (O_P1)
                cb_reserve_back(CB_IN0, IN0_CAP);
                inc_at(me.h2x, me.h2y, S_CTX_RDY);
                wait_ge(S_CTX_FLAG, g + 1);
                cb_push_back(CB_IN0, IN0_CAP);

                wait_ge(S_OPART_ARR, g + 1);
                land(CB_RED, RED_CAP);
                owner_ship_sq();                          // o_out^2 -> phub
                owner_recv_rstd_mod1(s, 6 * l + 2);       // r_post_attn + gw_att
                owner_ship_sq();                          // x_mid^2 -> phub
                owner_recv_rstd_mod2(s, 6 * l + 3);       // r_mlp + [s1_mlp, sh_mlp]
                owner_ship_xn();                          // XN_mlp -> H0
            }

            // Phase 5: K_GU + row H mcast + K_DOWN (all 64 compute cores!)
            recv_xn();
            cb_wait_front(CB_H, 2 * RT);
            const uint32_t lh = get_read_ptr(CB_H);
            {
                const uint32_t srcw = s_addr(S_SRC0 + 7);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = g + 1;
                for (uint32_t r = 0; r < RT; ++r) {
                    write_to(lh + 2 * r * T8, me.rlx, me.rly, hg_l1 + (r * 16 + 2 * me.x) * T8, 2 * T8);
                }
                noc_async_write(srcw, get_noc_addr(me.rlx, me.rly, s_addr(S_H0 + me.x)), 4);
                noc_async_writes_flushed();
            }
            cb_pop_front(CB_H, 2 * RT);

            if (me.has(R_QLEAD)) {  // R_ROWLEAD
                wait_all(S_H0, 8, g + 1);
                wait_ge(S_H_RDY, 7 * (g + 1));
                mcast_round(me.mrow, hg_l1, hg_l1, 16 * RT * T8, S_SRC0 + 3, S_H_FLAG, g + 1);
                land(CB_HG, 16 * RT);
            } else {
                cb_reserve_back(CB_HG, 16 * RT);
                inc_at(me.rlx, me.rly, S_H_RDY);
                wait_ge(S_H_FLAG, g + 1);
                cb_push_back(CB_HG, 16 * RT);
            }

            cb_wait_front(CB_DP, 4 * RT);
            const uint32_t ldp = get_read_ptr(CB_DP);
            {
                const uint32_t srcw = s_addr(S_SRC0 + 7);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = g + 1;
                for (uint32_t i = 0; i < 4; ++i) {
                    write_to(ldp + i * RT * T32, me.ox[i], me.oy[i], red_l1 + me.y * RT * T32, RT * T32);
                    noc_async_write(srcw, get_noc_addr(me.ox[i], me.oy[i], s_addr(S_DN0 + me.y)), 4);
                }
                noc_async_writes_flushed();
            }
            cb_pop_front(CB_DP, 4 * RT);

            // Phase 6: K_DOWN reduce + post_mlp + next XN (or H_fin at l == 33) on 32 Owners
            if (me.has(R_OWNER)) {
                wait_all(S_DN0, 8, g + 1);
                land(CB_RED, RED_CAP);
                owner_ship_sq();                          // mlp_out^2 -> phub
                owner_recv_rstd_mod1(s, 6 * l + 5);       // r_post_mlp + gw_mlp
                owner_ship_sq();                          // x_new^2 -> phub
                const uint32_t next_v = (l + 1 < E_L) ? (6 * (l + 1) + 0) : (E_L * 6);
                owner_recv_rstd_mod2(s, next_v);          // r_next + [s1_next, sh_next]
                owner_ship_xn();                          // XN_next (or H_fin) -> H0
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
        run_ctx_hub(me.rop0);
    } else if (me.has(R_H2)) {
        run_ctx_hub(me.rown);
    } else if (me.has(R_PHUB)) {
        run_phub();
    } else if (me.has(R_COMPUTE)) {
        run_compute();
    }
    noc_async_full_barrier();
}
