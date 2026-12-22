// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (G05_EXPERT) BRISC (NoC 1):
//   - K_IN / K_O / K_DOWN(kg=0): unicast x^2 -> Hub CB_STAT, inc S_STAT -> Hub multicasts CB_RSTD + S_GO!
//   - K_ADANORM: unicast xn -> Hub CB_XN -> Hub multicasts CB_XN!
//   - K_ATTN: unicast ctx -> Hub CB_CTX -> Hub multicasts CB_CTX!
//   - K_GU: unicast 2 h tiles -> Hub CB_HDOWN -> Hub multicasts CB_HDOWN!
#include "api/dataflow/dataflow_api.h"
#include "ge_defs.hpp"

using namespace g05;
using namespace ge;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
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

G05_OS void load_core(Core& c) {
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

G05_OS void boot(const Core& c) {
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

G05_OS void ship_sq(const Core& c, const Lay& L, uint32_t A, uint32_t stat_base, uint32_t n) {
    cb_point(CB_O32, A + L.o32, 1, T32);
    cb_wait_front(CB_O32, 1);
    noc_async_write(get_read_ptr(CB_O32), get_noc_addr(c.hubx, c.huby, stat_base + n * T32), T32);
    noc_async_write_barrier();
    inc_w(c.hubx, c.huby, S_STAT);
    cb_pop_front(CB_O32, 1);
}

G05_OS void op_end(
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
                rstd_src, mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, rstd_dst), T32, NCORES - 1, true);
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
    const uint32_t xn_base = cbase(CB_XN);
    const uint32_t ctx_base = cbase(CB_CTX);
    const uint32_t hdn_base = cbase(CB_HDOWN);
    const uint32_t rstd_base = cbase(CB_RSTD);
    const uint32_t stat_base = cbase(CB_STAT);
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
                    if (c.lin < E_D) {
                        ship_sq(c, L, A, stat_base, c.lin);
                    } else if (c.is_hub()) {
                        cb_point(CB_O32, A + L.o32, 1, T32);
                        cb_wait_front(CB_O32, 1);
                        rstd_src = get_read_ptr(CB_O32);
                    }
                    break;
                case K_ADANORM:
                    mc_addr = xn_base;
                    mc_bytes = E_D * T16;
                    if (c.lin < E_D) {
                        cb_point(CB_O16, A + L.o16, 1, T16);
                        cb_wait_front(CB_O16, 1);
                        noc_async_write(get_read_ptr(CB_O16), get_noc_addr(c.hubx, c.huby, xn_base + c.lin * T16), T16);
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, 1);
                    }
                    break;
                case K_QKV:
                    if (c.lin < E_QKV_PAIRS) {
                        cb_point(CB_O16, A + L.o16, 2, T16);
                        cb_wait_front(CB_O16, 2);
                        const uint32_t l1 = get_read_ptr(CB_O16);
                        for (uint32_t t = 0; t < 2; ++t) {
                            const uint32_t col = 2 * c.lin + t;
                            const uint32_t src = l1 + t * T16;
                            if (col < E_NQ) {
                                wrp(C_Q_E, T16, col, src);
                            } else if (col < 2 * E_NQ) {
                                wrp(C_G_E, T16, col - E_NQ, src);
                            } else if (col < 2 * E_NQ + E_NKV) {
                                wrp(C_KS_E, T16, col - 2 * E_NQ, src);
                            } else {
                                wrp(C_VS_E, T16, col - 2 * E_NQ - E_NKV, src);
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, 2);
                    }
                    break;
                case K_QKNORM:
                    if (c.lin < E_HQ + E_HKV) {
                        const bool is_k = (c.lin >= E_HQ);
                        const uint32_t h = is_k ? (c.lin - E_HQ) : c.lin;
                        const uint32_t dst_arg = is_k ? C_KS_E : C_Q_E;
                        cb_point(CB_O16, A + L.o16, E_HD, T16);
                        for (uint32_t d0 = 0; d0 < E_HD; d0 += 4) {
                            cb_wait_front(CB_O16, 4);
                            const uint32_t l1 = get_read_ptr(CB_O16);
                            for (uint32_t j = 0; j < 4; ++j) {
                                wrp(dst_arg, T16, h * E_HD + d0 + j, l1 + j * T16);
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O16, 4);
                        }
                    }
                    break;
                case K_ATTN:
                    mc_addr = ctx_base;
                    mc_bytes = E_NQ * T16;
                    if (c.lin < E_HQ) {
                        cb_point(CB_O16, A + L.o16, E_HD, T16);
                        for (uint32_t d0 = 0; d0 < E_HD; d0 += 4) {
                            cb_wait_front(CB_O16, 4);
                            noc_async_write(
                                get_read_ptr(CB_O16),
                                get_noc_addr(c.hubx, c.huby, ctx_base + (c.lin * E_HD + d0) * T16), 4 * T16);
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O16, 4);
                        }
                    }
                    break;
                case K_GU:
                    mc_addr = hdn_base;
                    mc_bytes = E_I * T16;
                    if (c.lin < E_GU_CORES) {
                        cb_point(CB_O16, A + L.o16, 2, T16);
                        cb_wait_front(CB_O16, 2);
                        const uint32_t l1 = get_read_ptr(CB_O16);
                        noc_async_write(l1, get_noc_addr(c.hubx, c.huby, hdn_base + (2 * c.lin) * T16), 2 * T16);
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, 2);
                    }
                    break;
                case K_DOWN:
                    if (c.lin < DOWN_KG * E_D) {
                        const uint32_t kg = c.lin / E_D, n = c.lin % E_D;
                        if (kg > 0) {
                            cb_point(CB_O32, A + L.o32, 1, T32);
                            cb_wait_front(CB_O32, 1);
                            const uint32_t ox = cra(C_NOCX0 + n % NCOL), oy = c.nocy[n / NCOL];
                            noc_async_write(get_read_ptr(CB_O32), get_noc_addr(ox, oy, A + L.part), T32);
                            noc_async_write_barrier();
                            inc_w(ox, oy, S_DOWN);
                            cb_pop_front(CB_O32, 1);
                        } else {
                            ship_sq(c, L, A, stat_base, n);
                        }
                    } else if (c.is_hub()) {
                        cb_point(CB_O32, A + L.o32, 1, T32);
                        cb_wait_front(CB_O32, 1);
                        rstd_src = get_read_ptr(CB_O32);
                    }
                    break;
                case K_OUT:
                    if (c.lin == 0) {
                        cb_point(CB_O32, A + L.o32, 1, T32);
                        cb_wait_front(CB_O32, 1);
                        const uint32_t dst = (step + 1 == num_steps) ? C_OUT : C_XT;
                        wrp(dst, T32, 0, get_read_ptr(CB_O32));
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O32, 1);
                    }
                    break;
                default: break;
            }
            op_end(c, k, mc_addr, mc_bytes, rstd_src, rstd_base);
            if (rstd_src) {
                cb_pop_front(CB_O32, 1);
            }
        }
    }
    noc_async_full_barrier();
}
