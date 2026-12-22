// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (DM05_EXPERT) BRISC (NoC 1):
//   - Boot barrier + hub-gather / single-packet multicast for CB_ACT & CB_RSTD + S_GO
//   - Output writers for K_IN, K_ADANORM, K_QKV, K_ATTN, K_O, K_RES_ADD, K_GU, K_DOWN, K_OUT
#include "api/dataflow/dataflow_api.h"
#include "de_defs.hpp"

using namespace dm05;
using namespace de;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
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
FORCE_INLINE void inc_w(uint32_t x, uint32_t y, uint32_t w, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, s_addr(w)), n);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}

struct Core {
    uint32_t x, y, lin, hubx, huby, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
    bool is_hub() const { return x == HUB_X && y == HUB_Y; }
};

DM_OS void load_core(Core& c) {
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.hubx = rta(R_HUBX);
    c.huby = rta(R_HUBY);
    c.gx0 = rta(R_GX0);
    c.gy0 = rta(R_GY0);
    c.gx1 = rta(R_GX1);
    c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < GRID_Y; ++i) {
        c.nocy[i] = rta(R_NOCY0 + i);
    }
}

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

DM_OS void boot(const Core& c) {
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

// Residual/tmp owner (core n in 0..31): ship sq tiles -> Hub CB_STAT (A + L.stat), inc S_STAT
DM_OS void ship_sq(const Core& c, const Lay& L, uint32_t A, uint32_t n) {
    cb_point(CB_O32, A + L.o32, RT, T32);
    cb_wait_front(CB_O32, RT);
    const uint32_t l32 = get_read_ptr(CB_O32);
    noc_async_write(l32, get_noc_addr(c.hubx, c.huby, A + L.stat + n * RT * T32), RT * T32);
    noc_async_write_barrier();
    inc_w(c.hubx, c.huby, S_STAT);
    cb_pop_front(CB_O32, RT);
}

DM_OS void op_end(
    const Core& c, uint32_t k, uint32_t mc_addr, uint32_t mc_bytes, uint32_t rstd_src, uint32_t rstd_dst) {
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    wait_ge(S_NCDONE, k + 1);
    inc_w(c.hubx, c.huby, S_ARR);
    if (c.is_hub()) {
        wait_ge(S_ARR, NCORES * (k + 1));
        if (mc_bytes) {
            noc_async_write_multicast(
                mc_addr, mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, mc_addr), mc_bytes, NCORES - 1, true);
            noc_async_writes_flushed();
        }
        if (rstd_src) {
            noc_async_write_multicast(
                rstd_src, mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, rstd_dst), RT * T32, NCORES - 1, true);
            noc_async_writes_flushed();
        }
        *s_ptr(S_GO) = k + 1;
        *s_ptr(S_SRC_GO) = k + 1;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_GO), mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, s_addr(S_GO)), NCORES - 1);
        noc_async_writes_flushed();
    }
    wait_ge(S_GO, k + 1);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    boot(c);
    const uint32_t num_steps = cra(C_NUM_STEPS);
    const uint32_t A = cbase(CB_ARENA);
    const uint32_t act_base = cbase(CB_ACT);
    const uint32_t rstd_base = cbase(CB_RSTD);
    uint32_t k = 0;

    for (uint32_t step = 0; step < num_steps; ++step) {
        for (uint32_t op = 0; op < N_OPS_STEP; ++op, ++k) {
            Op o;
            Lay L;
            take_oplay(o, L, k);
            uint32_t mc_addr = 0, mc_bytes = 0, rstd_src = 0;

            switch (o.kind) {
                case K_IN:
                case K_O:
                case K_RES_ADD:
                    if (c.lin < E_D) {
                        ship_sq(c, L, A, c.lin);
                    } else if (c.is_hub()) {
                        cb_point(CB_O32, A + L.o32, RT, T32);
                        cb_wait_front(CB_O32, RT);
                        rstd_src = get_read_ptr(CB_O32);
                    }
                    break;

                case K_ADANORM:
                    mc_addr = act_base;
                    mc_bytes = RT * E_D * T16;
                    if (c.lin < E_D) {
                        const uint32_t n = c.lin;
                        cb_point(CB_O16, A + L.o16, RT, T16);
                        cb_wait_front(CB_O16, RT);
                        const uint32_t l1 = get_read_ptr(CB_O16);
                        for (uint32_t r = 0; r < RT; ++r) {
                            noc_async_write(
                                l1 + r * T16, get_noc_addr(c.hubx, c.huby, act_base + (r * E_D + n) * T16), T16);
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, RT);
                    }
                    break;

                case K_QKV:
                    if (c.lin < E_HQ + 2 * E_HKV) {
                        const uint32_t h = c.lin;
                        cb_point(CB_O16, A + L.o16, 4 * RT, T16);
                        if (h < E_HQ + E_HKV) {
                            // Q or K: TRISC pushes per row r, per split-half pair d = 0..3 -> 2 tiles (d, d+4)
                            const bool is_q = (h < E_HQ);
                            const uint32_t kh = h - E_HQ;
                            for (uint32_t r = 0; r < RT; ++r) {
                                for (uint32_t d = 0; d < 4; ++d) {
                                    cb_wait_front(CB_O16, 2);
                                    const uint32_t l1 = get_read_ptr(CB_O16);
                                    if (is_q) {
                                        wrp(C_Q_E, T16, (h * RT + r) * E_HD + d, l1);
                                        wrp(C_Q_E, T16, (h * RT + r) * E_HD + d + 4, l1 + T16);
                                    } else {
                                        wrp(C_KS_E, T16, r * E_NKV + kh * E_HD + d, l1);
                                        wrp(C_KS_E, T16, r * E_NKV + kh * E_HD + d + 4, l1 + T16);
                                    }
                                    noc_async_writes_flushed();
                                    cb_pop_front(CB_O16, 2);
                                }
                            }
                        } else {
                            // V: TRISC pushes 4 pairs of 2*RT tiles directly
                            const uint32_t vh = h - (E_HQ + E_HKV);
                            for (uint32_t p = 0; p < 4; ++p) {
                                cb_wait_front(CB_O16, 2 * RT);
                                const uint32_t l1 = get_read_ptr(CB_O16);
                                for (uint32_t r = 0; r < RT; ++r) {
                                    wrp(C_VS_E, T16, r * E_NKV + vh * E_HD + 2 * p + 0, l1 + (2 * r + 0) * T16);
                                    wrp(C_VS_E, T16, r * E_NKV + vh * E_HD + 2 * p + 1, l1 + (2 * r + 1) * T16);
                                }
                                noc_async_writes_flushed();
                                cb_pop_front(CB_O16, 2 * RT);
                            }
                        }
                    }
                    break;

                case K_ATTN:
                    mc_addr = act_base;
                    mc_bytes = RT * E_NQ * T16;
                    if (c.lin < RT * E_HQ) {
                        const uint32_t r = c.lin / E_HQ, h = c.lin % E_HQ;
                        cb_point(CB_O16, A + L.o16, E_HD, T16);
                        cb_wait_front(CB_O16, E_HD);
                        const uint32_t l1 = get_read_ptr(CB_O16);
                        noc_async_write(
                            l1, get_noc_addr(c.hubx, c.huby, act_base + (r * E_NQ + h * E_HD) * T16), E_HD * T16);
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, E_HD);
                    }
                    break;

                case K_GU:
                    mc_addr = act_base;
                    mc_bytes = RT * E_I * T16;
                    if (c.lin < E_I / 2) {
                        cb_point(CB_O16, A + L.o16, 2 * RT, T16);
                        for (uint32_t j = 0; j < 2; ++j) {
                            const uint32_t p = 2 * c.lin + j;
                            const uint32_t kg = p / DOWN_K, kk = p % DOWN_K;
                            cb_wait_front(CB_O16, RT);
                            const uint32_t l1 = get_read_ptr(CB_O16);
                            for (uint32_t r = 0; r < RT; ++r) {
                                noc_async_write(
                                    l1 + r * T16,
                                    get_noc_addr(c.hubx, c.huby, act_base + ((kg * RT + r) * DOWN_K + kk) * T16), T16);
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O16, RT);
                        }
                    }
                    break;

                case K_DOWN:
                    if (c.lin < DOWN_KG * E_D) {
                        const uint32_t kg = c.lin / E_D, n = c.lin % E_D;
                        if (kg > 0) {
                            cb_point(CB_O32, A + L.o32, RT, T32);
                            cb_wait_front(CB_O32, RT);
                            const uint32_t l1 = get_read_ptr(CB_O32);
                            const uint32_t ox = cra(C_NOCX0 + n % NCOL), oy = c.nocy[n / NCOL];
                            const uint32_t dst = A + L.part + (kg - 1) * RT * T32;
                            noc_async_write(l1, get_noc_addr(ox, oy, dst), RT * T32);
                            noc_async_write_barrier();
                            inc_w(ox, oy, S_DOWN);
                            cb_pop_front(CB_O32, RT);
                        } else {
                            ship_sq(c, L, A, n);
                        }
                    } else if (c.is_hub()) {
                        cb_point(CB_O32, A + L.o32, RT, T32);
                        cb_wait_front(CB_O32, RT);
                        rstd_src = get_read_ptr(CB_O32);
                    }
                    break;

                case K_OUT:
                    if (c.lin == 0) {
                        cb_point(CB_O32, A + L.o32, RT, T32);
                        cb_point(CB_O16, A + L.o16, RT, T16);
                        cb_wait_front(CB_O32, RT);
                        cb_wait_front(CB_O16, RT);
                        const uint32_t l32 = get_read_ptr(CB_O32);
                        const uint32_t l16 = get_read_ptr(CB_O16);
                        const uint32_t dst32 = (step + 1 == num_steps) ? C_OUT : C_XT;
                        for (uint32_t r = 0; r < RT; ++r) {
                            wrp(dst32, T32, r, l32 + r * T32);
                            if (step + 1 < num_steps) {
                                wrp(C_XT16, T16, r, l16 + r * T16);
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O32, RT);
                        cb_pop_front(CB_O16, RT);
                    }
                    break;
                default: break;
            }
            op_end(c, k, mc_addr, mc_bytes, rstd_src, rstd_base);
            if (rstd_src) {
                cb_pop_front(CB_O32, RT);
            }
        }
    }
    noc_async_full_barrier();
}
