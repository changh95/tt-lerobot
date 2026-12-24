// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EVO_EXPERT) BRISC (NoC 1) — Acceleration 3:
//   - 2-core zero-exchange L1 K_LN (14 owners push X_E directly to (0,0)/(1,0)'s CB_R -> 1 hop, zero peer exchange!)
//   - Single-sender linked mcast_round (data + flag linked on NoC 1, ZERO full-torus write_barrier stalls!)
#include "api/dataflow/dataflow_api.h"
#include "ee_defs.hpp"

using namespace evo;
using namespace ee;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
EVO_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
FORCE_INLINE void inc_w(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, s_addr(w)), n);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}
FORCE_INLINE void mcast_flag(
    uint32_t x0,
    uint32_t y0,
    uint32_t x1,
    uint32_t y1,
    uint32_t ndst,
    uint32_t src_w,
    uint32_t flg_w,
    uint32_t val) {
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

// pi05-style linked data + flag multicast (src == dst inside rect -> ndst = rect_size - 1, sets self flag locally!)
FORCE_INLINE void mcast_round_self(
    uint32_t nx0,
    uint32_t ny0,
    uint32_t nx1,
    uint32_t ny1,
    uint32_t ndst_excl,
    uint32_t buf,
    uint32_t bytes,
    uint32_t flg_w,
    uint32_t val) {
    noc_async_write_multicast(buf, mcast_addr(nx0, ny0, nx1, ny1, buf), bytes, ndst_excl, true);
    noc_async_writes_flushed();
    *s_ptr(flg_w) = val;
    *s_ptr(S_SRC_FLG) = val;
    noc_semaphore_set_multicast(s_addr(S_SRC_FLG), mcast_addr(nx0, ny0, nx1, ny1, s_addr(flg_w)), ndst_excl);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, hubx, huby, colx, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
    uint32_t kg, p;
    bool in_kg;
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

EVO_OS void load_core(Core& c) {
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX);
    c.wfy = rta(R_WFY);
    c.hubx = rta(R_HUBX);
    c.huby = rta(R_HUBY);
    c.colx = rta(R_COLX);
    c.rowx0 = rta(R_ROWX0);
    c.rowx1 = rta(R_ROWX1);
    c.gx0 = rta(R_GX0);
    c.gy0 = rta(R_GY0);
    c.gx1 = rta(R_GX1);
    c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < GRID_Y; ++i) {
        c.nocy[i] = rta(R_NOCY0 + i);
    }
    c.in_kg = core_to_kg_p(c.x, c.y, c.kg, c.p);
}

struct BState {
    uint32_t gath0 = 0, gath1 = 0, gath_next = 0;
    uint32_t ln_r0 = 0, ln_r1 = 0, ln_peer = 0, ln_mdone = 0;
    uint32_t act3 = 0, o_part = 0, ff1_arr = 0, ff2 = 0, pool = 0, xattn = 0, vrow = 0;
    uint32_t q_in_rdy = 0, q_arr = 0, o_in_rdy = 0, ff1_in_rdy = 0, ff2_in_rdy = 0;
    uint32_t pool_in_rdy = 0, mlp1_in_rdy = 0, mlp2_in_rdy = 0, act2_rdy = 0, act3_rdy = 0;
    uint32_t xt_next = 0, step_go = 0;
};

constexpr uint32_t OP_WORDS = sizeof(Op) / 4;
constexpr uint32_t LAY_WORDS = sizeof(Lay) / 4;

FORCE_INLINE void take_oplay(Op& o, Lay& L, uint32_t k) {
    wait_ge(S_OPK, k + 1);
    volatile tt_l1_ptr uint32_t* d = s_ptr(S_SHARE);
    uint32_t* s = reinterpret_cast<uint32_t*>(&o);
    for (uint32_t i = 0; i < OP_WORDS; ++i) {
        s[i] = d[i];
    }
    s = reinterpret_cast<uint32_t*>(&L);
    for (uint32_t i = 0; i < LAY_WORDS; ++i) {
        s[i] = d[OP_WORDS + i];
    }
}

EVO_OS void boot(const Core& c) {
    for (uint32_t w = 0; w < S_WORDS; ++w) {
        *s_ptr(w) = 0;
    }
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(c.hubx, c.huby, sem_arr), 1);
    if (c.is_hub()) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(sem_go, mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, sem_go), NCORES - 1);
        noc_async_writes_flushed();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
}

EVO_OS void op_end(const Core& c, uint32_t k) {
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    wait_ge(S_NCDONE, k + 1);
    inc_w(c.hubx, c.huby, S_ARR);
    if (c.is_hub()) {
        wait_ge(S_ARR, NCORES * (k + 1));
        *s_ptr(S_GO) = k + 1;
        mcast_flag(c.gx0, c.gy0, c.gx1, c.gy1, NCORES - 1, S_SRC_GO, S_GO, k + 1);
    }
    wait_ge(S_GO, k + 1);
}

EVO_OS void prekv_in0_source(const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    constexpr uint32_t pc = PREKV_PIECE;
    const uint32_t q = c.x, r0 = c.y * PK_RPB;
    const auto src = bdram(C_FUSED_OUT, T16);
    const uint32_t dst = A + L.in0, y = c.nocy[c.y];
    for (uint32_t r = 0; r < PK_RPB; ++r) {
        const uint32_t row = (r0 + r < PKT) ? (r0 + r) : (PKT - 1);
        for (uint32_t kk = 0; kk < pc; ++kk) {
            noc_async_read_page(row * E_D + q * pc + kk, src, dst + (r * E_D + q * pc + kk) * T16);
        }
    }
    noc_async_read_barrier();
    if (q >= 1) {
        wait_ge(S_IV0 + q - 1, (k << 16) + 1);
    }
    for (uint32_t r = 0; r < PK_RPB; ++r) {
        const uint32_t a = dst + (r * E_D + q * pc) * T16;
        noc_async_write_multicast(a, mcast_addr(c.rowx0, y, c.rowx1, y, a), pc * T16, NCOL - 1, false);
    }
    noc_async_write_barrier();
    *s_ptr(S_IV0 + q) = (k << 16) + 1;
    mcast_flag(c.rowx0, y, c.rowx1, y, NCOL - 1, S_SRC_I, S_IV0 + q, (k << 16) + 1);
}

EVO_OS void prekv_write(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const uint32_t np = split_n(E_NKV / 2, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t p0 = split_0(E_NKV / 2, c.x), r0 = c.y * PK_RPB, n = 2 * PK_RPB;
    cb_point(CB_O8, A + L.o16, 4 * PK_RPB, T8);
    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t p = p0 + s;
        cb_wait_front(CB_O8, n);
        const uint32_t l1 = get_read_ptr(CB_O8);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t row = r0 + (i >> 1), col = 2 * p + (i & 1u), src = l1 + i * T8;
            if (row >= PKT) {
                continue;
            }
            if (col < E_NATT) {
                wrp(C_KC0 + o.layer, T8, row * E_NATT + col, src);
            } else {
                wrp(C_VC0 + o.layer, T8, row * E_NATT + (col - E_NATT), src);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_O8, n);
    }
}

EVO_OS void exec_once(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t k) {
    switch (o.kind) {
        case K_STATE1:
            if (c.lin < E_MLP) {
                cb_point(CB_O16, A + L.o16, 1, T16);
                cb_wait_front(CB_O16, 1);
                wrp(C_CTX_E, T16, c.lin, get_read_ptr(CB_O16));
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, 1);
            }
            break;
        case K_STATE2:
            if (c.lin < E_D) {
                cb_point(CB_O16, A + L.o16, 1, T16);
                cb_wait_front(CB_O16, 1);
                wrp(C_FUSED_OUT, T16, PT * E_D + c.lin, get_read_ptr(CB_O16));
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, 1);
            }
            break;
        case K_PREKV:
            if (c.y < PK_NB) {
                const uint32_t Akv = cbase(CB_KVC);
                if (c.x < E_D / PREKV_PIECE) {
                    prekv_in0_source(c, L, Akv, k);
                }
                prekv_write(o, c, L, Akv);
            }
            break;
        default: break;
    }
}

// Helper: Owner p (kg == 0) finished updating fp32 CB_XRES -> push bf16 copy (8 KB = 2x less NoC!) to 4-core L1 K_LN!
FORCE_INLINE void owner_push_xres_to_ln(const Core& c, uint32_t A) {
    const uint32_t half = (c.p >= 7u) ? 1u : 0u;
    const uint32_t lp = c.p - half * 7u;
    const uint32_t c0x = cra(C_NOCX0 + 2u * half + 0u), c0y = c.nocy[0];
    const uint32_t c1x = cra(C_NOCX0 + 2u * half + 1u), c1y = c.nocy[0];
    const uint32_t ln_dst = cbase(CB_R) + lp * 2u * T16;
    cb_point(CB_O32, cbase(CB_XRES), 2 * RT, T32);
    cb_point(CB_O16, A + SA_O16, 2 * RT, T16);
    cb_wait_front(CB_O32, 2 * RT);
    cb_wait_front(CB_O16, 2 * RT);
    const uint32_t l1 = get_read_ptr(CB_O16);
    noc_async_write(l1, get_noc_addr(c0x, c0y, ln_dst), 2u * T16);
    noc_async_write(l1 + 2u * T16, get_noc_addr(c1x, c1y, ln_dst), 2u * T16);
    noc_async_writes_flushed();
    inc_w(c0x, c0y, S_LN_R0);
    inc_w(c1x, c1y, S_LN_R1);
    cb_pop_front(CB_O32, 2 * RT);
    cb_pop_front(CB_O16, 2 * RT);
}

// 4-core parallel L1 K_LN: (0,0)/(2,0) do r=0 (14 bf16 tiles each), (1,0)/(3,0) do r=1 -> (0,0) 112 KB linked mcast!
EVO_NOINL void do_ln_brisc(
    const Core& c,
    BState& bs,
    uint32_t A,
    uint32_t inb0,
    uint32_t lx0,
    uint32_t ly0,
    uint32_t lx1,
    uint32_t ly1,
    uint32_t ndst,
    uint32_t flg_w,
    uint32_t flg_val) {
    if (c.lin >= 4u) {
        return;
    }
    const uint32_t r = c.lin & 1u;
    const uint32_t half = c.lin >> 1u;
    const uint32_t peer_x = cra(C_NOCX0 + (c.lin ^ 2u));
    const uint32_t c0x = cra(C_NOCX0 + 0u), cy = c.nocy[0];
    const uint32_t nx0 = cra(C_NOCX0 + lx0), nx1 = cra(C_NOCX0 + lx1);
    const uint32_t ny0 = c.nocy[ly0], ny1 = c.nocy[ly1];

    // 1. Gather 7 owners' bf16 X_E (28 KB = 2x less ingress!) into dedicated CB_R
    const uint32_t ln_r = cbase(CB_R);
    cb_point(CB_R, ln_r, 14u, T16);
    cb_reserve_back(CB_R, 14u);
    if (r == 0u) {
        bs.ln_r0 += 7u;
        wait_ge(S_LN_R0, bs.ln_r0);
    } else {
        bs.ln_r1 += 7u;
        wait_ge(S_LN_R1, bs.ln_r1);
    }
    cb_push_back(CB_R, 14u);

    // 2. 1-peer 8 KB partial-stats swap: (0,0)<->(2,0), (1,0)<->(3,0)
    const uint32_t ln_out = A + SA_LN_OUT;
    cb_point(CB_O32, ln_out, 2u, T32);
    cb_wait_front(CB_O32, 2u);
    noc_async_write(ln_out, get_noc_addr(peer_x, cy, ln_out + 2u * T32), 2u * T32);
    noc_async_writes_flushed();
    inc_w(peer_x, cy, S_LN_PEER);
    cb_pop_front(CB_O32, 2u);

    cb_point(CB_STATS, ln_out, 4u, T32);
    cb_reserve_back(CB_STATS, 4u);
    bs.ln_peer += 1u;
    wait_ge(S_LN_PEER, bs.ln_peer);
    cb_push_back(CB_STATS, 4u);

    // 3. Gather 3x 28 KB to (0,0) over 1-3 hop unicasts -> ONE single-sender 112 KB linked mcast_round_self!
    const uint32_t my_out = inb0 + (r * E_D + half * 14u) * T16;
    cb_point(CB_O16, my_out, 14u, T16);
    cb_wait_front(CB_O16, 14u);
    if (c.lin > 0u) {
        noc_async_write(my_out, get_noc_addr(c0x, cy, my_out), 14u * T16);
        noc_async_writes_flushed();
        inc_w(c0x, cy, S_LN_MDONE);
    } else {
        bs.ln_mdone += 3u;
        wait_ge(S_LN_MDONE, bs.ln_mdone);
        mcast_round_self(nx0, ny0, nx1, ny1, ndst - 1u, inb0, RT * E_D * T16, flg_w, flg_val);
    }
    cb_pop_front(CB_O16, 14u);
}

EVO_HOT void run_step_brisc(const Core& c, BState& bs, uint32_t A, uint32_t step, uint32_t num_steps) {
    const uint32_t inb0 = cbase(CB_INBUF) + INBUF0_OFF;
    const uint32_t inb1 = cbase(CB_INBUF) + INBUF1_OFF;
    const uint32_t c0x = cra(C_NOCX0 + 0u), c0y = c.nocy[0];
    const uint32_t ox_own = cra(C_NOCX0 + (c.p % 7u)), oy_own = c.nocy[c.p / 7u];

    // 1. K_ACT1, K_ACT2, K_ACT3 (28 cores: kg < 2)
    if (c.in_kg && c.kg < 2u) {
        if (step == 0u) {
            cb_point(CB_NOISE_L1, cbase(CB_NOISE_L1), RT, T32);
            cb_reserve_back(CB_NOISE_L1, RT);
            cb_push_back(CB_NOISE_L1, RT);
        } else {
            bs.step_go += 1u;
            wait_ge(S_STEP_GO, bs.step_go);
            cb_point(CB_IN0, cbase(CB_XTS) + T32, RT, T16);
            cb_reserve_back(CB_IN0, RT);
            cb_push_back(CB_IN0, RT);
        }
        const uint32_t n = c.kg * 14u + c.p;
        cb_point(CB_O16, A + SA_O16, RT, T16);
        cb_wait_front(CB_O16, RT);
        const uint32_t l1 = get_read_ptr(CB_O16);
        noc_async_write(l1, get_noc_addr(c0x, c0y, inb0 + n * T16), T16);
        noc_async_write(l1 + T16, get_noc_addr(c0x, c0y, inb0 + (E_D + n) * T16), T16);
        noc_async_writes_flushed();
        inc_w(c0x, c0y, S_GATH0);
        cb_pop_front(CB_O16, RT);
        if (c.lin == 0u) {
            bs.gath0 += E_D;
            wait_ge(S_GATH0, bs.gath0);
            mcast_round_self(c0x, c.nocy[0], cra(C_NOCX0 + 6u), c.nocy[3], 27u, inb0, RT * E_D * T16, S_ACT2_RDY, step + 1u);
        }

        // 2. K_ACT2 (same 28 cores)
        bs.act2_rdy += 1u;
        wait_ge(S_ACT2_RDY, bs.act2_rdy);
        cb_point(CB_IN0, inb0, RT * E_D, T16);
        cb_reserve_back(CB_IN0, RT * E_D);
        cb_push_back(CB_IN0, RT * E_D);

        cb_point(CB_O16, A + SA_O16, RT, T16);
        cb_wait_front(CB_O16, RT);
        const uint32_t l2 = get_read_ptr(CB_O16);
        noc_async_write(l2, get_noc_addr(c0x, c0y, inb1 + n * T16), T16);
        noc_async_write(l2 + T16, get_noc_addr(c0x, c0y, inb1 + (E_D + n) * T16), T16);
        noc_async_writes_flushed();
        inc_w(c0x, c0y, S_GATH0);
        cb_pop_front(CB_O16, RT);
        if (c.lin == 0u) {
            bs.gath0 += E_D;
            wait_ge(S_GATH0, bs.gath0);
            mcast_round_self(c0x, c.nocy[0], cra(C_NOCX0 + 6u), c.nocy[3], 27u, inb1, RT * E_D * T16, S_ACT3_RDY, step + 1u);
        }

        // 3. K_ACT3 (same 28 cores -> 14 owners' CB_XRES -> push directly to 4-core L1 K_LN1!)
        bs.act3_rdy += 1u;
        wait_ge(S_ACT3_RDY, bs.act3_rdy);
        cb_point(CB_IN0, inb1, RT * E_D, T16);
        cb_reserve_back(CB_IN0, RT * E_D);
        cb_push_back(CB_IN0, RT * E_D);
        if (c.kg == 0u) {
            cb_point(CB_XPM, A + SA_SH32, (ACT3_KG - 1u) * 2u * RT, T16);
            cb_reserve_back(CB_XPM, (ACT3_KG - 1u) * 2u * RT);
            bs.act3 += (ACT3_KG - 1u);
            wait_ge(S_ACT3, bs.act3);
            cb_push_back(CB_XPM, (ACT3_KG - 1u) * 2u * RT);
            owner_push_xres_to_ln(c, A);
        } else {
            cb_point(CB_O16, A + SA_O16, 2 * RT, T16);
            cb_wait_front(CB_O16, 2 * RT);
            noc_async_write(get_read_ptr(CB_O16), get_noc_addr(ox_own, oy_own, A + SA_SH32), 2u * RT * T16);
            noc_async_writes_flushed();
            inc_w(ox_own, oy_own, S_ACT3);
            cb_pop_front(CB_O16, 2 * RT);
        }
    }

    // 4. 8 DiT Layers (ZERO global barriers, 4-core parallel L1 K_LN, 2-core parallel XATTN mcast!)
    for (uint32_t l = 0; l < E_L; ++l) {
        const uint32_t g = step * E_L + l;

        // 4a. K_LN1 (4 cores -> K_Q rect (0,0)..(NCOL-1, 2))
        do_ln_brisc(c, bs, A, inb0, 0, 0, NCOL - 1u, 2u, 3u * NCOL, S_Q_IN_RDY, g + 1u);

        // 4b. K_Q (32 cores: lin < 32)
        if (c.lin < E_NATT) {
            bs.q_in_rdy += 1u;
            wait_ge(S_Q_IN_RDY, bs.q_in_rdy);
            cb_point(CB_IN0, inb0, RT * E_D, T16);
            cb_reserve_back(CB_IN0, RT * E_D);
            cb_push_back(CB_IN0, RT * E_D);

            const uint32_t h = c.lin / E_HD, d = c.lin % E_HD;
            cb_point(CB_O16, A + SA_O16, RT, T16);
            cb_wait_front(CB_O16, RT);
            const uint32_t l1 = get_read_ptr(CB_O16);
            const uint32_t qdst = cbase(CB_QBUF) + d * T16;
            for (uint32_t r = 0; r < RT; ++r) {
                const uint32_t base_lin = (r * E_HEADS + h) * XATTN_NP;
                for (uint32_t ch = 0; ch < XATTN_NP; ++ch) {
                    const uint32_t tlin = base_lin + ch;
                    noc_async_write(
                        l1 + r * T16, get_noc_addr(cra(C_NOCX0 + (tlin % NCOL)), c.nocy[tlin / NCOL], qdst), T16);
                }
            }
            noc_async_writes_flushed();
            for (uint32_t r = 0; r < RT; ++r) {
                const uint32_t base_lin = (r * E_HEADS + h) * XATTN_NP;
                for (uint32_t ch = 0; ch < XATTN_NP; ++ch) {
                    const uint32_t tlin = base_lin + ch;
                    inc_w(cra(C_NOCX0 + (tlin % NCOL)), c.nocy[tlin / NCOL], S_Q_ARR);
                }
            }
            cb_pop_front(CB_O16, RT);
        }

        // 4c. K_XATTN (64 cores: 100% L1 K/V/MASK, balanced chunks, 2-core parallel 64 KB mcast from (0,0)+(1,0)!)
        if (c.lin < RT * E_HEADS * XATTN_NP) {
            const uint32_t qh = c.lin / XATTN_NP;
            const uint32_t ch = c.lin % XATTN_NP;
            const uint32_t r = qh / E_HEADS, h = qh % E_HEADS;
            uint32_t t0 = 0u, n = 0u;
            xattn_chunk_range(ch, t0, n);

            bs.q_arr += E_HD;
            wait_ge(S_Q_ARR, bs.q_arr);
            cb_point(CB_Q, cbase(CB_QBUF), E_HD, T16);
            cb_point(CB_KV, cbase(CB_KVC) + l * (2u * 6u * E_HD * T8), 2 * n * E_HD, T8);
            cb_point(CB_MSK, cbase(CB_CTX_MSK), n, T16);
            cb_reserve_back(CB_Q, E_HD);
            cb_reserve_back(CB_KV, 2 * n * E_HD);
            cb_reserve_back(CB_MSK, n);
            cb_push_back(CB_Q, E_HD);
            cb_push_back(CB_KV, 2 * n * E_HD);
            cb_push_back(CB_MSK, n);

            if (ch > 0u) {
                const uint32_t owner_lin = qh * XATTN_NP;
                const uint32_t ox = cra(C_NOCX0 + owner_lin % NCOL), oy = c.nocy[owner_lin / NCOL];
                const uint32_t slot = ch - 1u;
                cb_point(CB_OP, A + SA_X_OP, E_HD, T16);
                cb_point(CB_PM, A + SA_X_PM, 1, T16);
                cb_point(CB_PL, A + SA_X_PL, 1, T32);
                cb_wait_front(CB_OP, E_HD);
                cb_wait_front(CB_PM, 1);
                cb_wait_front(CB_PL, 1);
                noc_async_write(get_read_ptr(CB_OP), get_noc_addr(ox, oy, A + SA_X_IN0 + slot * E_HD * T16), E_HD * T16);
                noc_async_write(get_read_ptr(CB_PM), get_noc_addr(ox, oy, A + SA_X_XPM + slot * T16), T16);
                noc_async_write(get_read_ptr(CB_PL), get_noc_addr(ox, oy, A + SA_X_PART + slot * T32), T32);
                noc_async_writes_flushed();
                inc_w(ox, oy, S_XATTN);
                cb_pop_front(CB_OP, E_HD);
                cb_pop_front(CB_PM, 1);
                cb_pop_front(CB_PL, 1);
            } else {
                if constexpr (XATTN_NP > 1u) {
                    constexpr uint32_t nrem = XATTN_NP - 1u;
                    cb_point(CB_IN0, A + SA_X_IN0, nrem * E_HD, T16);
                    cb_point(CB_XPM, A + SA_X_XPM, nrem, T16);
                    cb_point(CB_PART, A + SA_X_PART, nrem, T32);
                    cb_reserve_back(CB_IN0, nrem * E_HD);
                    cb_reserve_back(CB_XPM, nrem);
                    cb_reserve_back(CB_PART, nrem);
                    bs.xattn += nrem;
                    wait_ge(S_XATTN, bs.xattn);
                    cb_push_back(CB_IN0, nrem * E_HD);
                    cb_push_back(CB_XPM, nrem);
                    cb_push_back(CB_PART, nrem);
                }
                cb_point(CB_O16, A + SA_O16, E_HD, T16);
                cb_wait_front(CB_O16, E_HD);
                noc_async_write(
                    get_read_ptr(CB_O16), get_noc_addr(c0x, c0y, inb1 + (r * E_NATT + h * E_HD) * T16), E_HD * T16);
                noc_async_writes_flushed();
                inc_w(c0x, c0y, S_GATH0);
                cb_pop_front(CB_O16, E_HD);
            }
            if (c.lin == 0u) {
                bs.gath0 += RT * E_HEADS;
                wait_ge(S_GATH0, bs.gath0);
                mcast_round_self(
                    c0x, c.nocy[0], cra(C_NOCX0 + 6u), c.nocy[7], 55u, inb1, RT * E_NATT * T16, S_O_IN_RDY, g + 1u);
            }
        }

        // 4d. K_O (56 cores: kg < 4)
        if (c.in_kg && c.kg < O_KG) {
            bs.o_in_rdy += 1u;
            wait_ge(S_O_IN_RDY, bs.o_in_rdy);
            cb_point(CB_IN0, inb1, RT * E_NATT, T16);
            cb_reserve_back(CB_IN0, RT * E_NATT);
            cb_push_back(CB_IN0, RT * E_NATT);
            if (c.kg == 0u) {
                cb_point(CB_S32, cbase(CB_XRES), 2 * RT, T32);
                cb_reserve_back(CB_S32, 2 * RT);
                cb_push_back(CB_S32, 2 * RT);

                cb_point(CB_XPM, A + SA_SH32, (O_KG - 1u) * 2u * RT, T16);
                cb_reserve_back(CB_XPM, (O_KG - 1u) * 2u * RT);
                bs.o_part += (O_KG - 1u);
                wait_ge(S_O_PART, bs.o_part);
                cb_push_back(CB_XPM, (O_KG - 1u) * 2u * RT);
                owner_push_xres_to_ln(c, A);
            } else {
                cb_point(CB_O16, A + SA_O16, 2 * RT, T16);
                cb_wait_front(CB_O16, 2 * RT);
                const uint32_t dst = A + SA_SH32 + (c.kg - 1u) * 2u * RT * T16;
                noc_async_write(get_read_ptr(CB_O16), get_noc_addr(ox_own, oy_own, dst), 2u * RT * T16);
                noc_async_writes_flushed();
                inc_w(ox_own, oy_own, S_O_PART);
                cb_pop_front(CB_O16, 2 * RT);
            }
        }

        // 4e. K_LN2 (4 cores -> full grid for K_FF1 across all 7 rects)
        do_ln_brisc(c, bs, A, inb0, 0, 0, NCOL - 1u, GRID_Y - 1u, NCORES, S_FF1_IN_RDY, g + 1u);

        // 4f. K_FF1 (56 cores -> 7 disjoint rects IN PARALLEL with linked mcast_round!)
        if (c.in_kg && c.p < 8u) {
            bs.ff1_in_rdy += 1u;
            wait_ge(S_FF1_IN_RDY, bs.ff1_in_rdy);
            cb_point(CB_IN0, inb0, RT * E_D, T16);
            cb_reserve_back(CB_IN0, RT * E_D);
            cb_push_back(CB_IN0, RT * E_D);

            uint32_t lx0, ly0, lx1, ly1, ndst;
            kg_rect_logical(c.kg, lx0, ly0, lx1, ly1, ndst);
            const uint32_t ldx = cra(C_NOCX0 + lx0), ldy = c.nocy[ly0];
            cb_point(CB_O16, A + SA_O16, 2 * RT, T16);
            cb_wait_front(CB_O16, 2 * RT);
            const uint32_t l1 = get_read_ptr(CB_O16);
            noc_async_write(l1, get_noc_addr(ldx, ldy, inb1 + (2u * c.p) * T16), 2u * T16);
            noc_async_write(l1 + 2u * T16, get_noc_addr(ldx, ldy, inb1 + (FF2_K + 2u * c.p) * T16), 2u * T16);
            noc_async_writes_flushed();
            inc_w(ldx, ldy, S_FF1_ARR);
            cb_pop_front(CB_O16, 2 * RT);

            if (c.p == 0u) {
                bs.ff1_arr += 8u;
                wait_ge(S_FF1_ARR, bs.ff1_arr);
                mcast_round_self(
                    cra(C_NOCX0 + lx0), c.nocy[ly0], cra(C_NOCX0 + lx1), c.nocy[ly1], ndst - 1u, inb1, RT * FF2_K * T16,
                    S_FF2_IN_RDY, g + 1u);
            }
        }

        // 4g. K_FF2 (98 cores: all 7 disjoint rects!)
        if (c.in_kg) {
            bs.ff2_in_rdy += 1u;
            wait_ge(S_FF2_IN_RDY, bs.ff2_in_rdy);
            cb_point(CB_IN0, inb1, RT * FF2_K, T16);
            cb_reserve_back(CB_IN0, RT * FF2_K);
            cb_push_back(CB_IN0, RT * FF2_K);
            if (c.kg == 0u) {
                cb_point(CB_S32, cbase(CB_XRES), 2 * RT, T32);
                cb_reserve_back(CB_S32, 2 * RT);
                cb_push_back(CB_S32, 2 * RT);

                cb_point(CB_XPM, A + SA_SH32, (FF2_KG - 1u) * 2u * RT, T16);
                cb_reserve_back(CB_XPM, (FF2_KG - 1u) * 2u * RT);
                bs.ff2 += (FF2_KG - 1u);
                wait_ge(S_FF2, bs.ff2);
                cb_push_back(CB_XPM, (FF2_KG - 1u) * 2u * RT);
                owner_push_xres_to_ln(c, A);
            } else {
                cb_point(CB_O16, A + SA_O16, 2 * RT, T16);
                cb_wait_front(CB_O16, 2 * RT);
                const uint32_t dst = A + SA_SH32 + (c.kg - 1u) * 2u * RT * T16;
                noc_async_write(get_read_ptr(CB_O16), get_noc_addr(ox_own, oy_own, dst), 2u * RT * T16);
                noc_async_writes_flushed();
                inc_w(ox_own, oy_own, S_FF2);
                cb_pop_front(CB_O16, 2 * RT);
            }
        }
    }

    // 5. K_LNOUT (4 cores -> full grid for 98 K_POOL cores)
    do_ln_brisc(c, bs, A, inb0, 0, 0, NCOL - 1u, GRID_Y - 1u, NCORES, S_POOL_IN_RDY, step + 1u);

    // 6. K_POOL (98 cores)
    if (c.in_kg) {
        bs.pool_in_rdy += 1u;
        wait_ge(S_POOL_IN_RDY, bs.pool_in_rdy);
        invalidate_l1_cache();

        const uint32_t h0 = pool_h0(c.kg);
        const uint32_t nchunks = pool_nh(c.kg) * 2u;
        cb_point(CB_IN0, cbase(CB_POOL_IN0), 2u * POOL_CH, T16);
        for (uint32_t cc = 0; cc < nchunks; ++cc) {
            cb_reserve_back(CB_IN0, POOL_CH);
            const uint32_t dst_in0 = get_write_ptr(CB_IN0);
            const uint32_t h = h0 + (cc >> 1);
            const uint32_t ch = cc & 1u;
            const uint32_t rt = h >> 5, rr = h & 31u;
            const uint32_t sb = (rr >> 4) * 256u + (rr & 15u) * 8u;
            for (uint32_t kk = 0; kk < POOL_CH; ++kk) {
                const uint32_t ct = ch * POOL_CH + kk;
                const uint32_t* st_p = reinterpret_cast<const uint32_t*>(inb0 + (rt * E_D + ct) * T16);
                uint32_t* dt_p = reinterpret_cast<uint32_t*>(dst_in0 + kk * T16);
                for (uint32_t w = 0; w < 8; ++w) {
                    dt_p[w] = st_p[sb + w];
                    dt_p[128 + w] = st_p[sb + 128 + w];
                }
            }
            asm volatile("fence" ::: "memory");
            cb_push_back(CB_IN0, POOL_CH);
        }

        if (c.kg > 0u) {
            cb_point(CB_O16, A + SA_O16, 2, T16);
            cb_wait_front(CB_O16, 2);
            const uint32_t dst = A + SA_SH32 + (c.kg - 1u) * 2u * T16;
            noc_async_write(get_read_ptr(CB_O16), get_noc_addr(ox_own, oy_own, dst), 2u * T16);
            noc_async_writes_flushed();
            inc_w(ox_own, oy_own, S_POOL);
            cb_pop_front(CB_O16, 2);
        } else {
            cb_point(CB_XPM, A + SA_SH32, (POOL_KG - 1u) * 2u, T16);
            cb_reserve_back(CB_XPM, (POOL_KG - 1u) * 2u);
            bs.pool += (POOL_KG - 1u);
            wait_ge(S_POOL, bs.pool);
            cb_push_back(CB_XPM, (POOL_KG - 1u) * 2u);

            cb_point(CB_O16, A + SA_O16, 2, T16);
            cb_wait_front(CB_O16, 2);
            noc_async_write(get_read_ptr(CB_O16), get_noc_addr(c0x, c0y, inb1 + (2u * c.p) * T16), 2u * T16);
            noc_async_writes_flushed();
            inc_w(c0x, c0y, S_GATH0);
            cb_pop_front(CB_O16, 2);
            if (c.lin == 0u) {
                bs.gath0 += 14u;
                wait_ge(S_GATH0, bs.gath0);
                mcast_round_self(c.gx0, c.nocy[0], c.gx1, c.nocy[2], 3u * NCOL - 1u, inb1, E_D * T16, S_MLP1_IN_RDY, step + 1u);
            }
        }
    }

    // 7. K_MLP1 (32 cores: lin < 32)
    if (c.lin < E_MLP) {
        bs.mlp1_in_rdy += 1u;
        wait_ge(S_MLP1_IN_RDY, bs.mlp1_in_rdy);
        cb_point(CB_IN0, inb1, E_D, T16);
        cb_reserve_back(CB_IN0, E_D);
        cb_push_back(CB_IN0, E_D);

        cb_point(CB_O16, A + SA_O16, 1, T16);
        cb_wait_front(CB_O16, 1);
        noc_async_write(get_read_ptr(CB_O16), get_noc_addr(c0x, c0y, inb0 + c.lin * T16), T16);
        noc_async_writes_flushed();
        inc_w(c0x, c0y, S_GATH0);
        cb_pop_front(CB_O16, 1);
        if (c.lin == 0u) {
            bs.gath0 += E_MLP;
            wait_ge(S_GATH0, bs.gath0);
            mcast_round_self(c.gx0, c.nocy[0], c.gx1, c.nocy[4], 5u * NCOL - 1u, inb0, E_MLP * T16, S_MLP2_IN_RDY, step + 1u);
        }
    }

    // 8. K_MLP2 (50 cores: lin < 50) + L1-resident Euler update on cores 0, 1
    if (c.lin < HORIZON) {
        bs.mlp2_in_rdy += 1u;
        wait_ge(S_MLP2_IN_RDY, bs.mlp2_in_rdy);
        cb_point(CB_IN0, inb0, E_MLP, T16);
        cb_reserve_back(CB_IN0, E_MLP);
        cb_push_back(CB_IN0, E_MLP);

        const uint32_t h = c.lin;
        cb_point(CB_O32, A + SA_O32, 2, T32);
        cb_wait_front(CB_O32, 1);
        const uint32_t l1 = get_read_ptr(CB_O32);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        volatile tt_l1_ptr uint32_t* tmp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + SA_ROWTMP);
        for (uint32_t w = 0; w < 16; ++w) {
            tmp[w] = src[w];
            tmp[16 + w] = src[256 + w];
        }
        asm volatile("fence" ::: "memory");
        const uint32_t dst_c = h >> 5;
        const uint32_t dx = cra(C_NOCX0 + dst_c), dy = c.nocy[0];
        noc_async_write(A + SA_ROWTMP, get_noc_addr(dx, dy, A + SA_VRAW + (h & 31u) * 128u), 128u);
        noc_async_writes_flushed();
        inc_w(dx, dy, S_VROW);
        cb_pop_front(CB_O32, 1);

        if (c.lin < 2u) {
            const uint32_t n_expect = (c.lin == 0u) ? 32u : (HORIZON - 32u);
            bs.vrow += n_expect;
            wait_ge(S_VROW, bs.vrow);
            invalidate_l1_cache();

            cb_point(CB_S32, cbase(CB_XTS), 1, T32);
            cb_point(CB_PART, A + SA_SH32, 1, T32);
            cb_reserve_back(CB_S32, 1);
            cb_reserve_back(CB_PART, 1);
            volatile tt_l1_ptr uint32_t* dst =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_PART));
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t db = (r >> 4) * 512u + (r & 15u) * 16u;
                if (r < n_expect) {
                    volatile tt_l1_ptr uint32_t* srow =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + SA_VRAW + r * 128u);
                    for (uint32_t w = 0; w < 16; ++w) {
                        dst[db + w] = srow[w];
                        dst[db + 256 + w] = srow[16 + w];
                    }
                } else {
                    for (uint32_t w = 0; w < 16; ++w) {
                        dst[db + w] = 0;
                        dst[db + 256 + w] = 0;
                    }
                }
            }
            asm volatile("fence" ::: "memory");
            cb_push_back(CB_S32, 1);
            cb_push_back(CB_PART, 1);

            cb_point(CB_O16, A + SA_O16, 1, T16);
            cb_wait_front(CB_O32, 1);
            cb_wait_front(CB_O16, 1);
            if (step + 1u == num_steps) {
                wrp(C_OUT, T32, c.lin, get_read_ptr(CB_O32));
                noc_async_writes_flushed();
            } else {
                // Update L1-resident fp32 x_t + gather x_t16[1] to (0,0) -> ONE 4 KB linked mcast + S_STEP_GO!
                noc_async_write(get_read_ptr(CB_O32), get_noc_addr(c.colx, c.nocy[c.y], cbase(CB_XTS)), T32);
                const uint32_t xt16_base = cbase(CB_XTS) + T32;
                if (c.lin == 1u) {
                    noc_async_write(get_read_ptr(CB_O16), get_noc_addr(c0x, c0y, xt16_base + T16), T16);
                    noc_async_write_barrier();
                    inc_w(c0x, c0y, S_XT_NEXT);
                } else {
                    noc_async_write(get_read_ptr(CB_O16), get_noc_addr(c0x, c0y, xt16_base), T16);
                    noc_async_write_barrier();
                    bs.xt_next += 1u;
                    wait_ge(S_XT_NEXT, bs.xt_next);
                    mcast_round_self(
                        c0x, c.nocy[0], cra(C_NOCX0 + 6u), c.nocy[3], 27u, xt16_base, 2u * T16, S_STEP_GO, step + 1u);
                }
            }
            cb_pop_front(CB_O32, 1);
            cb_pop_front(CB_O16, 1);
        }
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    boot(c);
    wait_ge(S_CTRL_RDY, 1);
    const uint32_t num_steps = s_ptr(S_CTRL)[0];
    const uint32_t A = cbase(CB_ARENA);

    for (uint32_t op = 0; op < N_OPS_ONCE; ++op) {
        Op o;
        Lay L;
        take_oplay(o, L, op);
        exec_once(o, L, c, A, op);
        op_end(c, op);
    }

    BState bs;
    for (uint32_t step = 0; step < num_steps; ++step) {
        run_step_brisc(c, bs, A, step, num_steps);
    }
    noc_async_full_barrier();
}
