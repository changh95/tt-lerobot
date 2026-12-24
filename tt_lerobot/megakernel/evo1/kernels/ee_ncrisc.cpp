// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EVO_EXPERT) NCRISC (NoC 0) — Step 2B Roofline Architecture:
//   - ONCE (11 ops): STATE1, STATE2, 8x PREKV, LOAD_KVC (loads 8L bfp8 K/V + mask + noise + pre-zeros CB_POOL_IN0)
//   - STEP (num_steps): PURE continuous depth-8 trid DRAM weight & bias streaming (w8 + b16 + bff1)!
//     ZERO global barriers, ZERO activation reads, ZERO stalls on BRISC/TRISC!
#include "api/dataflow/dataflow_api.h"
#include "ee_defs.hpp"

using namespace evo;
using namespace ee;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
EVO_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
EVO_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t item, uint32_t item_bytes, uint32_t l1) {
    const uint32_t bank = item % N_BANKS;
    const uint32_t slot = item / N_BANKS;
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, cra(arena_arg) + reg_off + slot * item_bytes), l1, item_bytes);
}
EVO_NOINL void rd_tiles(uint32_t arg, uint32_t page0, uint32_t n_tiles, uint32_t l1) {
    const auto acc = dram(arg, T16);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        noc_async_read_page(page0 + i, acc, l1 + i * T16);
    }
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
FORCE_INLINE void wait_credits(uint32_t word0, uint32_t n, const uint32_t* base, uint32_t add) {
    for (uint32_t r = 0; r < n; ++r) {
        while (s_read(word0 + r) < base[r] + add) {
        }
    }
}
FORCE_INLINE void mcast_flag(
    uint32_t x0,
    uint32_t y0,
    uint32_t x1,
    uint32_t y1,
    uint32_t ndst,
    uint32_t src,
    uint32_t dst,
    uint32_t bytes,
    uint32_t src_w,
    uint32_t flg_w,
    uint32_t val) {
    if (bytes) {
        noc_async_write_multicast(src, mcast_addr(x0, y0, x1, y1, dst), bytes, ndst, true);
        noc_async_writes_flushed();
    }
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, hubx, huby, colx, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
    uint32_t bank, w8_off, w8_pages, b16_off, b16_pages;
    uint32_t kg, p;
    bool in_kg;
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
    c.bank = rta(R_BANK);
    c.w8_off = rta(R_W8_OFF);
    c.w8_pages = rta(R_W8_PAGES);
    c.b16_off = rta(R_B16_OFF);
    c.b16_pages = rta(R_B16_PAGES);
    c.in_kg = core_to_kg_p(c.x, c.y, c.kg, c.p);
}

constexpr uint32_t OP_WORDS = sizeof(Op) / 4;
constexpr uint32_t LAY_WORDS = sizeof(Lay) / 4;

FORCE_INLINE void share_oplay(const Op& o, const Lay& L, uint32_t k) {
    volatile tt_l1_ptr uint32_t* d = s_ptr(S_SHARE);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(&o);
    for (uint32_t i = 0; i < OP_WORDS; ++i) {
        d[i] = s[i];
    }
    s = reinterpret_cast<const uint32_t*>(&L);
    for (uint32_t i = 0; i < LAY_WORDS; ++i) {
        d[OP_WORDS + i] = s[i];
    }
    asm volatile("fence" ::: "memory");
    *s_ptr(S_OPK) = k + 1;
}

EVO_OS void push_opd_once(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    const uint32_t A_op = (o.kind == K_PREKV) ? cbase(CB_KVC) : A;
    uint32_t kind = K_NOP, a0 = 0, a1 = 0, a2 = 0;
    uint32_t in0_abs = A_op + L.in0;
    switch (o.kind) {
        case K_STATE1:
            if (c.lin < E_MLP) {
                kind = K_STATE1;
            }
            break;
        case K_STATE2:
            if (c.lin < E_D) {
                kind = K_STATE2;
                in0_abs = cbase(CB_INBUF) + INBUF0_OFF;
            }
            break;
        case K_PREKV:
            if (c.y < PK_NB && split_n(E_NKV / 2, c.x) > 0) {
                kind = K_PREKV;
                a0 = split_n(E_NKV / 2, c.x);
                a1 = split_0(E_NKV / 2, c.x);
                a2 = L.w_slots;
            }
            break;
        default: break;
    }
    d[OD_KIND] = kind;
    d[OD_LAYER] = o.layer;
    d[OD_ARG0] = a0;
    d[OD_ARG1] = a1;
    d[OD_ARG2] = a2;
    d[OD_A + OA_IN0] = in0_abs;
    d[OD_A + OA_W] = A_op + L.w;
    d[OD_A + OA_S16] = A_op + L.s16;
    d[OD_A + OA_O16] = A_op + L.o16;
    cb_push_back(CB_OPD, 1);
}

EVO_OS void prekv_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k) {
    const uint32_t np = split_n(E_NKV / 2, c.x);
    if (np == 0) {
        return;
    }
    constexpr uint32_t nq = E_D / PREKV_PIECE;
    constexpr uint32_t pt = 2 * PREKV_PIECE;
    const uint32_t p0 = split_0(E_NKV / 2, c.x), wpages = np * nq, itiles = PK_RPB * PREKV_PIECE;
    cb_point(CB_W, A + L.w, L.w_slots * pt, T8);
    cb_point(CB_IN0, A + L.in0, nq * itiles, T16);
    cb_point(CB_S16, A + L.s16, 16, T16);
    const uint32_t fl = k << 16;
    uint32_t ip = 0, wc = 0, wp = 0, sp = 0;
    while (ip < nq || wp < wpages || sp < np) {
        if (ip < nq && s_read(S_IV0 + ip) >= fl + 1) {
            cb_push_back(CB_IN0, itiles);
            ++ip;
        }
        if (wc < wpages && cb_free(CB_W) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(CB_W, pt);
            ++wp;
        }
        if (sp < np && cb_free(CB_S16) >= 2) {
            const uint32_t p = p0 + sp;
            cb_reserve_back(CB_S16, 2);
            const uint32_t a16 = get_write_ptr(CB_S16);
            rdp(C_BKV, T16, o.layer * E_NKV + 2 * p + 0, a16);
            rdp(C_BKV, T16, o.layer * E_NKV + 2 * p + 1, a16 + T16);
            noc_async_read_barrier();
            cb_push_back(CB_S16, 2);
            ++sp;
        }
    }
}

EVO_OS void prekv_feed_w(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t k, uint32_t* wbase) {
    constexpr uint32_t nq = E_D / PREKV_PIECE;
    constexpr uint32_t pb = 2 * PREKV_PIECE * T8;
    const uint32_t np = split_n(E_NKV / 2, c.x), pages = np * nq;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(C_WKV0 + o.layer), g0 = split_0(E_NKV / 2, c.x) * nq;
    const uint32_t s0 = A + L.stage, dst = A + L.w;
    const uint32_t y0 = c.nocy[0], y1 = c.nocy[PK_NB - 1];
    auto issue = [&](uint32_t j) {
        const uint32_t g = g0 + j;
        noc_async_read_set_trid(1 + (j & 1));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(g % N_BANKS, warena + (g / N_BANKS) * pb), s0 + (j & 1) * pb, pb);
    };
    issue(0);
    if (pages > 1) {
        issue(1);
    }
    for (uint32_t j = 0; j < pages; ++j) {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (j & 1))) {
        }
        invalidate_l1_cache();
        wait_credits(S_W_RDY0, PK_NB, wbase, j + 1);
        mcast_flag(
            c.colx, y0, c.colx, y1, PK_NB, s0 + (j & 1) * pb, dst + (j % L.w_slots) * pb, pb, S_SRC_W, S_W_VAL,
            (k << 16) + j + 1);
        if (j + 2 < pages) {
            issue(j + 2);
        }
    }
    noc_async_read_set_trid(0);
    for (uint32_t r = 0; r < PK_NB; ++r) {
        wbase[r] += pages;
    }
}

EVO_OS void exec_once(const Op& o, const Lay& L, const Core& c, uint32_t A, uint32_t k, uint32_t* wbase) {
    const uint32_t inb0 = cbase(CB_INBUF) + INBUF0_OFF;
    switch (o.kind) {
        case K_STATE1:
            if (c.lin < E_MLP) {
                cb_point(CB_IN0, A + L.in0, 1, T16);
                cb_point(CB_W, A + L.w, 1, T8);
                cb_point(CB_S16, A + L.s16, 1, T16);
                cb_reserve_back(CB_IN0, 1);
                cb_reserve_back(CB_W, 1);
                cb_reserve_back(CB_S16, 1);
                rdp(C_STATE_IN, T16, 0, get_write_ptr(CB_IN0));
                rd_bank(C_WST1, 0, c.lin, 1 * T8, get_write_ptr(CB_W));
                rdp(C_BST1, T16, c.lin, get_write_ptr(CB_S16));
                noc_async_read_barrier();
                cb_push_back(CB_IN0, 1);
                cb_push_back(CB_W, 1);
                cb_push_back(CB_S16, 1);
            }
            break;
        case K_STATE2:
            if (c.lin < E_D) {
                cb_point(CB_IN0, inb0, E_MLP, T16);
                cb_point(CB_W, A + L.w, E_MLP, T8);
                cb_point(CB_S16, A + L.s16, 1, T16);
                cb_reserve_back(CB_IN0, E_MLP);
                cb_reserve_back(CB_W, E_MLP);
                cb_reserve_back(CB_S16, 1);
                rd_tiles(C_CTX_E, 0, E_MLP, get_write_ptr(CB_IN0));
                rd_bank(C_WST2, 0, c.lin, E_MLP * T8, get_write_ptr(CB_W));
                rdp(C_BST2, T16, c.lin, get_write_ptr(CB_S16));
                noc_async_read_barrier();
                cb_push_back(CB_IN0, E_MLP);
                cb_push_back(CB_W, E_MLP);
                cb_push_back(CB_S16, 1);
            }
            break;
        case K_PREKV: {
            const uint32_t Akv = cbase(CB_KVC);
            if (c.y < PK_NB) {
                prekv_receive(o, c, L, Akv, k);
            } else if (c.y == WF_Y) {
                prekv_feed_w(o, c, L, Akv, k, wbase);
            }
            break;
        }
        case K_LOAD_KVC: {
            // 1. Load all 8 layers' bfp8 K/V + CTX_MASK ONCE into persistent L1 (CB_KVC / CB_CTX_MSK)
            if (c.lin < RT * E_HEADS * XATTN_NP) {
                const uint32_t qh = c.lin / XATTN_NP;
                const uint32_t ch = c.lin % XATTN_NP;
                const uint32_t h = qh % E_HEADS;
                uint32_t t0 = 0u, n = 0u;
                xattn_chunk_range(ch, t0, n);
                const uint32_t am = cbase(CB_CTX_MSK);
                for (uint32_t i = 0; i < n; ++i) {
                    rdp(C_CTX_MASK, T16, t0 + i, am + i * T16);
                }
                const uint32_t kvc_base = cbase(CB_KVC);
                for (uint32_t l = 0; l < E_L; ++l) {
                    const uint32_t lbase = kvc_base + l * (2u * 6u * E_HD * T8);
                    const auto kacc = dram(C_KC0 + l, T8);
                    const auto vacc = dram(C_VC0 + l, T8);
                    for (uint32_t i = 0; i < n; ++i) {
                        for (uint32_t d = 0; d < E_HD; ++d) {
                            const uint32_t pg = (t0 + i) * E_NATT + h * E_HD + d;
                            // Store K in [d][i] layout -> contiguous across i for ct_dim=n Q@K^T!
                            noc_async_read_page(pg, kacc, lbase + (d * n + i) * T8);
                            // Store V in [i][d] layout -> contiguous across d for ct_dim=4 P@V!
                            noc_async_read_page(pg, vacc, lbase + ((n + i) * E_HD + d) * T8);
                        }
                    }
                }
            }
            // 2. Load initial fp32 noise ONCE into CB_NOISE_L1 (28 K_ACT1 cores) & CB_XTS (cores 0, 1)
            if (c.in_kg && c.kg < 2u) {
                const uint32_t an = cbase(CB_NOISE_L1);
                rdp(C_NOISE, T32, 0, an);
                rdp(C_NOISE, T32, 1, an + T32);
            }
            if (c.lin < 2u) {
                rdp(C_NOISE, T32, c.lin, cbase(CB_XTS));
            }
            // 3. Pre-zero CB_POOL_IN0 (2 * 14 tiles) ONCE while DRAM reads are in flight
            if (c.in_kg) {
                uint32_t* zp = reinterpret_cast<uint32_t*>(cbase(CB_POOL_IN0));
                for (uint32_t w = 0; w < 2u * POOL_CH * (T16 / 4u); ++w) {
                    zp[w] = 0u;
                }
                asm volatile("fence" ::: "memory");
            }
            noc_async_read_barrier();
            break;
        }
        default: break;
    }
}

// ------------------------------------------------------------------ Continuous multi-step trid ring (like pi05 mk_ncrisc.cpp)
template <uint32_t PAGE_TILES, uint32_t PAGE_BYTES, uint32_t TRID0, uint32_t DEPTH>
struct BankRing {
    uint32_t cb = 0, base = 0, end = 0, wr = 0;
    uint32_t bank = 0, addr_base = 0;
    uint32_t step_pages = 0, total_pages = 0;
    uint32_t issued = 0, cur_step_pg = 0;
    uint32_t in_flight = 0, issue_slot = 0, done_slot = 0;

    void init(uint32_t cb_, uint32_t base_, uint32_t ring_pages, uint32_t bank_, uint32_t addr_base_, uint32_t step_pages_, uint32_t num_steps) {
        cb = cb_;
        base = base_;
        end = base_ + ring_pages * PAGE_BYTES;
        wr = base_;
        bank = bank_;
        addr_base = addr_base_;
        step_pages = step_pages_;
        total_pages = step_pages_ * num_steps;
        cb_point(cb_, base_, ring_pages * PAGE_TILES, PAGE_BYTES / PAGE_TILES);
    }

    FORCE_INLINE bool try_issue() {
        if (issued >= total_pages || in_flight >= DEPTH) {
            return false;
        }
        if (cb_free(cb) < PAGE_TILES * (in_flight + 1u)) {
            return false;
        }
        noc_async_read_set_trid(TRID0 + issue_slot);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, addr_base + cur_step_pg * PAGE_BYTES), wr, PAGE_BYTES);
        wr += PAGE_BYTES;
        if (wr >= end) {
            wr = base;
        }
        issue_slot = (issue_slot + 1u == DEPTH) ? 0u : (issue_slot + 1u);
        ++issued;
        ++cur_step_pg;
        if (cur_step_pg == step_pages) {
            cur_step_pg = 0u;
        }
        ++in_flight;
        return true;
    }

    FORCE_INLINE bool try_complete() {
        if (in_flight == 0u) {
            return false;
        }
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, TRID0 + done_slot)) {
            return false;
        }
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        cb_push_back(cb, PAGE_TILES);
        done_slot = (done_slot + 1u == DEPTH) ? 0u : (done_slot + 1u);
        --in_flight;
        return true;
    }

    FORCE_INLINE bool done() const { return issued >= total_pages && in_flight == 0u; }
};

struct Bff1Ring {
    uint32_t base = 0, end = 0, wr = 0;
    uint32_t p_ff1 = 0, total_pairs = 0;
    uint32_t issued = 0, in_flight = 0, issue_slot = 0, done_slot = 0;

    void init(uint32_t base_, uint32_t p_ff1_, uint32_t total_pairs_) {
        base = base_;
        end = base_ + BFF1_RING_PAGES * 2u * T16;
        wr = base_;
        p_ff1 = p_ff1_;
        total_pairs = total_pairs_;
        cb_point(CB_BFF1, base_, BFF1_RING_PAGES * 2u, T16);
    }

    FORCE_INLINE bool try_issue() {
        if (issued >= total_pairs || in_flight >= 2u) {
            return false;
        }
        if (cb_free(CB_BFF1) < 2u * (in_flight + 1u)) {
            return false;
        }
        noc_async_read_set_trid(13u + issue_slot);
        const auto acc = dram(C_BFF1_STEP, T16);
        const uint32_t pg0 = issued * E_FF + 2u * p_ff1;
        noc_async_read_page(pg0 + 0u, acc, wr);
        noc_async_read_page(pg0 + 1u, acc, wr + T16);
        wr += 2u * T16;
        if (wr >= end) {
            wr = base;
        }
        issue_slot ^= 1u;
        ++issued;
        ++in_flight;
        return true;
    }

    FORCE_INLINE bool try_complete() {
        if (in_flight == 0u) {
            return false;
        }
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 13u + done_slot)) {
            return false;
        }
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        cb_push_back(CB_BFF1, 2u);
        done_slot ^= 1u;
        --in_flight;
        return true;
    }

    FORCE_INLINE bool done() const { return issued >= total_pairs && in_flight == 0u; }
};

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    cb_reserve_back(CB_CONST, CST_N);
    for (uint32_t i = 0; i < CST_N; ++i) {
        rdp(C_CONST, T16, i, get_write_ptr(CB_CONST) + i * T16);
    }
    const uint32_t A = cbase(CB_ARENA);
    rdp(C_CTRL, 64, 0, A);
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(CB_CONST, CST_N);

    volatile tt_l1_ptr uint32_t* ctrl_in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A);
    const uint32_t num_steps = ctrl_in[0];
    const uint32_t dt_bits = ctrl_in[1];

    volatile tt_l1_ptr uint32_t* sc = s_ptr(S_CTRL);
    sc[0] = num_steps;
    sc[1] = dt_bits;
    asm volatile("fence" ::: "memory");
    *s_ptr(S_CTRL_RDY) = 1;

    // Boot header for TRISC (read ONCE: num_steps, dt_bits, x, y, lin, A, inbuf, xres, xts, qbuf, ctx_msk, pool_in0, kvc, noise_l1)
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* hd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    hd[0] = num_steps;
    hd[1] = dt_bits;
    hd[2] = c.x;
    hd[3] = c.y;
    hd[4] = c.lin;
    hd[5] = A;
    hd[6] = cbase(CB_INBUF);
    hd[7] = cbase(CB_XRES);
    hd[8] = cbase(CB_XTS);
    hd[9] = cbase(CB_QBUF);
    hd[10] = cbase(CB_CTX_MSK);
    hd[11] = cbase(CB_POOL_IN0);
    hd[12] = cbase(CB_KVC);
    hd[13] = cbase(CB_NOISE_L1);
    hd[14] = cbase(CB_R);
    cb_push_back(CB_OPD, 1);

    uint32_t wbase[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t op = 0; op < N_OPS_ONCE; ++op) {
        const Op o = describe_once(op);
        const Lay L = layout_once(o);
        share_oplay(o, L, op);
        push_opd_once(o, L, c, A);
        exec_once(o, L, c, A, op, wbase);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        *s_ptr(S_NCDONE) = op + 1;
        wait_ge(S_GO, op + 1);
    }

    // ---------------- Barrier-free STEP phase: pure continuous trid DRAM weight & bias streaming!
    const bool has_bff1 = (c.in_kg && c.p < 8u);
    if (c.w8_pages == 0u && c.b16_pages == 0u && !has_bff1) {
        return;
    }

    BankRing<W8_PAGE_TILES, W8_PAGE_BYTES, 1u, 8u> rw;
    BankRing<1u, T16, 9u, 4u> rb;
    Bff1Ring rf;

    if (c.w8_pages > 0u) {
        rw.init(CB_W, A + SA_W, W8_RING_PAGES, c.bank, cra(C_W8_STREAM) + c.w8_off, c.w8_pages, num_steps);
    }
    if (c.b16_pages > 0u) {
        rb.init(CB_S16, A + SA_S16, B16_RING_PAGES, c.bank, cra(C_B16_STREAM) + c.b16_off, c.b16_pages, num_steps);
    }
    if (has_bff1) {
        rf.init(A + SA_BFF1, c.kg * 8u + c.p, num_steps * E_L);
    }

    while (!(rw.done() && rb.done() && rf.done())) {
        // Biases first (small & gate layer starts), then continuous depth-8 w8 stream!
        rb.try_complete();
        rb.try_issue();
        rf.try_complete();
        rf.try_issue();
        rw.try_complete();
        rw.try_issue();
    }
    noc_async_read_set_trid(0);
    noc_async_full_barrier();
}
