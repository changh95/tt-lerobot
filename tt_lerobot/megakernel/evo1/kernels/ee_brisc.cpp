// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EVO_EXPERT) BRISC (NoC 1):
//   Zero full-grid multicast congestion: writes activation tiles directly to DRAM scratch (xn_e, ctx_e, h_e)
//   at full 8-bank DRAM write bandwidth, keeping NoC-1 completely uncongested!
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

struct Core {
    uint32_t x, y, lin, wfx, wfy, hubx, huby, colx, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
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

EVO_OS void exec_op(
    const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t k, uint32_t step, uint32_t num_steps) {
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
                if (c.x < E_D / PREKV_PIECE) {
                    prekv_in0_source(c, L, A, k);
                }
                prekv_write(o, c, L, A);
            }
            break;
        case K_ACT1:
            if (c.lin < E_D) {
                const uint32_t n = c.lin;
                cb_point(CB_O16, A + L.o16, RT, T16);
                cb_wait_front(CB_O16, RT);
                const uint32_t l1 = get_read_ptr(CB_O16);
                for (uint32_t r = 0; r < RT; ++r) {
                    wrp(C_XN_E, T16, r * E_D + n, l1 + r * T16);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, RT);
            }
            break;
        case K_ACT2:
            if (c.lin < E_D) {
                const uint32_t n = c.lin;
                cb_point(CB_O16, A + L.o16, RT, T16);
                cb_wait_front(CB_O16, RT);
                const uint32_t l1 = get_read_ptr(CB_O16);
                for (uint32_t r = 0; r < RT; ++r) {
                    wrp(C_CTX_E, T16, r * E_D + n, l1 + r * T16);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, RT);
            }
            break;
        case K_ACT3:
        case K_O:
            if (c.lin < E_D) {
                const uint32_t n = c.lin;
                cb_point(CB_O32, A + L.o32, RT, T32);
                cb_wait_front(CB_O32, RT);
                const uint32_t l1 = get_read_ptr(CB_O32);
                for (uint32_t r = 0; r < RT; ++r) {
                    wrp(C_X_E, T32, r * E_D + n, l1 + r * T32);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O32, RT);
            }
            break;
        case K_LN:
            if (c.lin < RT) {
                const uint32_t r = c.lin;
                cb_point(CB_O16, A + L.o16, E_D, T16);
                cb_wait_front(CB_O16, E_D);
                // 1 single contiguous 56 KB multicast per core (only 2 total!) into CB_INBUF!
                const uint32_t dst = cbase(CB_INBUF) + r * E_D * T16;
                noc_async_write_multicast_loopback_src(
                    get_read_ptr(CB_O16), mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, dst), E_D * T16, NCORES, false);
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, E_D);
            }
            break;
        case K_Q:
            if (c.lin < E_NATT / 2) {
                const uint32_t p = c.lin;
                cb_point(CB_O16, A + L.o16, 2 * RT, T16);
                cb_wait_front(CB_O16, 2 * RT);
                const uint32_t l1 = get_read_ptr(CB_O16);
                for (uint32_t r = 0; r < RT; ++r) {
                    for (uint32_t t = 0; t < 2; ++t) {
                        const uint32_t col = 2 * p + t;
                        const uint32_t h = col / E_HD, d = col % E_HD;
                        wrp(C_Q_E, T16, (h * RT + r) * E_HD + d, l1 + (2 * r + t) * T16);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, 2 * RT);
            }
            break;
        case K_XATTN:
            if (c.lin < RT * E_HEADS * XATTN_NP) {
                const uint32_t qh = c.lin / XATTN_NP;
                const uint32_t ch = c.lin % XATTN_NP;
                const uint32_t r = qh / E_HEADS, h = qh % E_HEADS;
                const uint32_t owner_lin = qh * XATTN_NP;
                const uint32_t ox = cra(C_NOCX0 + owner_lin % NCOL), oy = c.nocy[owner_lin / NCOL];

                cb_point(CB_OP, A + L.op_, E_HD, T16);
                cb_point(CB_PM, A + L.pm, 1, T16);
                cb_point(CB_PL, A + L.pl, 1, T32);
                cb_wait_front(CB_OP, E_HD);
                cb_wait_front(CB_PM, 1);
                cb_wait_front(CB_PL, 1);
                if (ch == 0) {
                    invalidate_l1_cache();
                    const uint32_t* s_op = reinterpret_cast<const uint32_t*>(get_read_ptr(CB_OP));
                    uint32_t* d_op = reinterpret_cast<uint32_t*>(A + L.in0);
                    for (uint32_t w = 0; w < E_HD * (T16 / 4); ++w) {
                        d_op[w] = s_op[w];
                    }
                    const uint32_t* s_pm = reinterpret_cast<const uint32_t*>(get_read_ptr(CB_PM));
                    uint32_t* d_pm = reinterpret_cast<uint32_t*>(A + L.s16);
                    for (uint32_t w = 0; w < T16 / 4; ++w) {
                        d_pm[w] = s_pm[w];
                    }
                    const uint32_t* s_pl = reinterpret_cast<const uint32_t*>(get_read_ptr(CB_PL));
                    uint32_t* d_pl = reinterpret_cast<uint32_t*>(A + L.part);
                    for (uint32_t w = 0; w < T32 / 4; ++w) {
                        d_pl[w] = s_pl[w];
                    }
                    asm volatile("fence" ::: "memory");
                    *s_ptr(S_XATTN_SELF) = *s_ptr(S_XATTN_SELF) + 1;
                } else {
                    noc_async_write(
                        get_read_ptr(CB_OP), get_noc_addr(ox, oy, A + L.in0 + ch * E_HD * T16), E_HD * T16);
                    noc_async_write(get_read_ptr(CB_PM), get_noc_addr(ox, oy, A + L.s16 + ch * T16), T16);
                    noc_async_write(get_read_ptr(CB_PL), get_noc_addr(ox, oy, A + L.part + ch * T32), T32);
                    noc_async_write_barrier();
                    inc_w(ox, oy, S_XATTN);
                }
                cb_pop_front(CB_OP, E_HD);
                cb_pop_front(CB_PM, 1);
                cb_pop_front(CB_PL, 1);

                if (ch == 0) {
                    const auto dst = bdram(C_CTX_E, T16);
                    cb_point(CB_O16, A + L.o16, E_HD, T16);
                    cb_wait_front(CB_O16, E_HD);
                    const uint32_t l1 = get_read_ptr(CB_O16);
                    for (uint32_t d = 0; d < E_HD; ++d) {
                        noc_async_write_page(r * E_NATT + h * E_HD + d, dst, l1 + d * T16);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O16, E_HD);
                }
            }
            break;
        case K_FF1:
            if (c.lin < E_FF / 2) {
                const uint32_t p = c.lin;
                const uint32_t kg = (2 * p) / FF2_K, kk = (2 * p) % FF2_K;
                const auto dst = bdram(C_H_E, T16);
                cb_point(CB_O16, A + L.o16, 2 * RT, T16);
                cb_wait_front(CB_O16, 2 * RT);
                const uint32_t l1 = get_read_ptr(CB_O16);
                for (uint32_t r = 0; r < RT; ++r) {
                    const uint32_t pg = (kg * RT + r) * FF2_K + kk;
                    noc_async_write_page(pg + 0, dst, l1 + (2 * r + 0) * T16);
                    noc_async_write_page(pg + 1, dst, l1 + (2 * r + 1) * T16);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, 2 * RT);
            }
            break;
        case K_FF2:
            if (c.lin < FF2_KG * (E_D / 2)) {
                const uint32_t kg = c.lin / (E_D / 2), p = c.lin % (E_D / 2);
                cb_point(CB_O32, A + L.o32, 2 * RT, T32);
                cb_wait_front(CB_O32, 2 * RT);
                const uint32_t l1 = get_read_ptr(CB_O32);
                if (kg > 0) {
                    const uint32_t ox = cra(C_NOCX0 + p % NCOL), oy = c.nocy[p / NCOL];
                    const uint32_t dst = A + L.part + (kg - 1) * 2 * RT * T32;
                    noc_async_write(l1, get_noc_addr(ox, oy, dst), 2 * RT * T32);
                    noc_async_write_barrier();
                    inc_w(ox, oy, S_FF2);
                } else {
                    for (uint32_t r = 0; r < RT; ++r) {
                        wrp(C_X_E, T32, r * E_D + 2 * p + 0, l1 + (2 * r + 0) * T32);
                        wrp(C_X_E, T32, r * E_D + 2 * p + 1, l1 + (2 * r + 1) * T32);
                    }
                    noc_async_writes_flushed();
                }
                cb_pop_front(CB_O32, 2 * RT);
            }
            break;
        case K_POOL:
            if (c.lin < POOL_KG * (E_D / 2)) {
                const uint32_t kg = c.lin / (E_D / 2), p = c.lin % (E_D / 2);
                if (kg > 0) {
                    cb_point(CB_O32, A + L.o32, 2, T32);
                    cb_wait_front(CB_O32, 2);
                    const uint32_t ox = cra(C_NOCX0 + p % NCOL), oy = c.nocy[p / NCOL];
                    const uint32_t dst = A + L.part + (kg - 1) * 2 * T32;
                    noc_async_write(get_read_ptr(CB_O32), get_noc_addr(ox, oy, dst), 2 * T32);
                    noc_async_write_barrier();
                    inc_w(ox, oy, S_POOL);
                    cb_pop_front(CB_O32, 2);
                } else {
                    cb_point(CB_O16, A + L.o16, 2, T16);
                    cb_wait_front(CB_O16, 2);
                    const uint32_t l1 = get_read_ptr(CB_O16);
                    wrp(C_CTX_E, T16, 2 * p + 0, l1);
                    wrp(C_CTX_E, T16, 2 * p + 1, l1 + T16);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O16, 2);
                }
            }
            break;
        case K_MLP1:
            if (c.lin < E_MLP / 2) {
                const uint32_t p = c.lin;
                cb_point(CB_O16, A + L.o16, 2, T16);
                cb_wait_front(CB_O16, 2);
                const uint32_t l1 = get_read_ptr(CB_O16);
                wrp(C_XN_E, T16, 2 * p + 0, l1);
                wrp(C_XN_E, T16, 2 * p + 1, l1 + T16);
                noc_async_writes_flushed();
                cb_pop_front(CB_O16, 2);
            }
            break;
        case K_MLP2:
            if (c.lin < HORIZON) {
                const uint32_t h = c.lin;
                cb_point(CB_O32, A + L.o32, 2, T32);
                cb_wait_front(CB_O32, 1);
                const uint32_t l1 = get_read_ptr(CB_O32);
                invalidate_l1_cache();
                volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
                volatile tt_l1_ptr uint32_t* tmp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + L.row_tmp);
                for (uint32_t w = 0; w < 16; ++w) {
                    tmp[w] = src[w];
                    tmp[16 + w] = src[256 + w];
                }
                asm volatile("fence" ::: "memory");
                const uint32_t dst_c = h >> 5;
                const uint32_t dx = cra(C_NOCX0 + dst_c), dy = c.nocy[0];
                noc_async_write(A + L.row_tmp, get_noc_addr(dx, dy, A + L.vraw + (h & 31u) * 128), 128);
                noc_async_write_barrier();
                inc_w(dx, dy, S_VROW);
                cb_pop_front(CB_O32, 1);

                if (c.lin < 2) {
                    cb_point(CB_O16, A + L.o16, 1, T16);
                    cb_wait_front(CB_O32, 1);
                    cb_wait_front(CB_O16, 1);
                    const uint32_t dst32 = (step + 1 == num_steps) ? C_OUT : C_XT;
                    wrp(dst32, T32, c.lin, get_read_ptr(CB_O32));
                    if (step + 1 < num_steps) {
                        wrp(C_XT16, T16, c.lin, get_read_ptr(CB_O16));
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O32, 1);
                    cb_pop_front(CB_O16, 1);
                }
            }
            break;
        default: break;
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
    uint32_t k = 0;

    for (uint32_t op = 0; op < N_OPS_ONCE; ++op, ++k) {
        Op o;
        Lay L;
        take_oplay(o, L, k);
        exec_op(o, L, c, A, k, 0, num_steps);
        op_end(c, k);
    }

    for (uint32_t step = 0; step < num_steps; ++step) {
        for (uint32_t op = 0; op < N_OPS_STEP; ++op, ++k) {
            Op o;
            Lay L;
            take_oplay(o, L, k);
            exec_op(o, L, c, A, k, step, num_steps);
            op_end(c, k);
        }
    }
    noc_async_full_barrier();
}
