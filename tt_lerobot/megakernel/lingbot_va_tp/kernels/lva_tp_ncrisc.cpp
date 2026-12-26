// SPDX-License-Identifier: Apache-2.0
//
// LingBot-VA Multi-Chip Tensor-Parallel (TP=2 & TP=4) — NCRISC (NoC 0):
//   - Direct 8-bank sharded bfp8 weight prefetch (depth-4 trid)
//   - Dual-NoC Hub1 (odd K-blocks, handles BOTH even & odd n_kb and K_BLOCK_O=8 for TP=4!)
//   - Row-9 Sender depth-8 trid local owner partial gather into Fabric staging ring!
//   - Hub 2-phase RMS-stat arrival for exact full-width RMSNorm(3072)!
//   - Parallel pos||neg Video FlashAttention & 8-way Split-K Action FlashAttention!
#include "api/dataflow/dataflow_api.h"
#include "lva_tp_defs.hpp"
#include "lva_tp_fabric.hpp"

using namespace lva;
using namespace lvd_tp;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
LVA_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
LVA_NOINL void rd_bank(uint32_t arena_arg, uint32_t reg_off, uint32_t item, uint32_t item_bytes, uint32_t l1) {
    const uint32_t bank = item % N_BANKS;
    const uint32_t slot = item / N_BANKS;
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, cra(arena_arg) + reg_off + slot * item_bytes), l1, item_bytes);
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
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}
FORCE_INLINE volatile tt_l1_ptr uint32_t* ctrl_ptr() {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + S_CTRL_OFF);
}
FORCE_INLINE volatile tt_l1_ptr uint32_t* share_ptr() {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + S_SHARE_OFF);
}

struct Core {
    uint32_t x, y, lin, hubx, huby, gx0, gy0, gx1, gy1;
    uint32_t nocx[NCOL];
    uint32_t nocy[GRID_Y];
    uint32_t sender_k;
    uint32_t banks[4];
    uint32_t rank_all, rank_qk, rank_v, rank_ffrem;
    bool is_hub() const { return lin == HUB_LIN; }
    bool is_hub1() const { return lin == HUB1_LIN; }
    bool is_owner() const { return lin < D_T; }
    bool is_reducer() const { return lin >= RED_BASE && lin < RED_BASE + N_REDUCERS; }
    bool is_red_tp() const { return lin >= RED_BASE && lin < RED_BASE + N_RED_TP; }
    bool is_sender() const { return sender_k < N_SENDERS; }
    bool in_mcast_rows() const { return y < GRID_Y - 1u; }
};

LVA_OS void load_core(Core& c) {
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.hubx = rta(R_HUBX);
    c.huby = rta(R_HUBY);
    c.gx0 = rta(R_GX0);
    c.gy0 = rta(R_GY0);
    c.gx1 = rta(R_GX1);
    c.gy1 = rta(R_GY1);
    for (uint32_t i = 0; i < NCOL; ++i) c.nocx[i] = cra(C_NOCX0 + i);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
    c.sender_k = sender_k_of(c.x, c.y);

    const bool is_w = (c.lin < D_T) ? owner_is_west(c.lin) : true;
    constexpr uint32_t ALL_BANKS[8] = {
        get_compile_time_arg_val(CT_B0 + 0), get_compile_time_arg_val(CT_B0 + 1),
        get_compile_time_arg_val(CT_B0 + 2), get_compile_time_arg_val(CT_B0 + 3),
        get_compile_time_arg_val(CT_B4 + 0), get_compile_time_arg_val(CT_B4 + 1),
        get_compile_time_arg_val(CT_B4 + 2), get_compile_time_arg_val(CT_B4 + 3),
    };
    for (uint32_t b = 0; b < 4; ++b) c.banks[b] = ALL_BANKS[(is_w ? 0u : 4u) + b];
    auto half_rank = [&](uint32_t lo, uint32_t hi) -> uint32_t {
        if (c.lin < lo || c.lin >= hi) return 0u;
        uint32_t r = 0u;
        for (uint32_t m = lo; m < c.lin; ++m) {
            if (owner_is_west(m) == is_w) ++r;
        }
        return r;
    };
    c.rank_all = half_rank(0u, D_T);
    c.rank_qk = half_rank(0u, D_TP);
    c.rank_v = half_rank(D_TP, 2u * D_TP);
    c.rank_ffrem = half_rank(0u, FF1_REM_N);
}

constexpr uint32_t OP_WORDS = sizeof(Op) / 4;
constexpr uint32_t LAY_WORDS = sizeof(Lay) / 4;

FORCE_INLINE void share_oplay(const Op& o, const Lay& L, uint32_t k) {
    volatile tt_l1_ptr uint32_t* d = share_ptr();
    const uint32_t* s = reinterpret_cast<const uint32_t*>(&o);
    for (uint32_t i = 0; i < OP_WORDS; ++i) d[i] = s[i];
    s = reinterpret_cast<const uint32_t*>(&L);
    for (uint32_t i = 0; i < LAY_WORDS; ++i) d[OP_WORDS + i] = s[i];
    asm volatile("fence" ::: "memory");
    *s_ptr(S_OPK) = k + 1;
}

constexpr uint32_t K_DONE = 255;

LVA_OS void push_done() {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) d[i] = 0;
    d[OD_KIND] = K_DONE;
    cb_push_back(CB_OPD, 1);
}

LVA_OS void push_opd(
    const Op& o,
    const Lay& L,
    const Core& c,
    uint32_t A,
    uint32_t pass,
    uint32_t num_steps,
    uint32_t is_first,
    uint32_t active_kv,
    uint32_t n_active_splits,
    const uint32_t* kv_bits,
    uint32_t delta_bits,
    uint32_t g_pos_bits,
    uint32_t g_neg_bits,
    uint32_t ar_slot,
    uint32_t stat_slot) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) d[i] = 0;
    uint32_t kind = K_NOP, a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint32_t stat_off = RED_STAT_OFF;
    uint32_t o32_off = L.o32;

    switch (o.kind) {
        case K_IN:
            if (c.is_owner()) {
                kind = K_IN;
                a0 = (pass > 0) ? 1u : 0u;
            } else if (c.is_reducer()) {
                kind = K_REDUCE_L1;
                stat_off = RED_STAT_OFF;
                o32_off = RED_O32_OFF;
            } else if (c.is_hub()) {
                kind = K_HUB_STAT;
                a0 = STAT_LN;
                stat_off = HUB_STAT_OFF;
                o32_off = HUB_O32_OFF;
            }
            break;
        case K_NORM:
            if (c.is_owner()) {
                kind = K_NORM;
                a0 = o.sub_mode;
                a1 = is_first;
            }
            break;
        case K_QKV1:
            if (c.lin < D_TP) {
                kind = K_QKV1;
                a0 = 0u;  // Q + K (2 cols)
            } else if (c.lin < 2u * D_TP) {
                kind = K_QKV1;
                a0 = 1u;  // V (1 col)
            } else if (c.is_red_tp()) {
                kind = K_REDUCE_L1;
                stat_off = RED_STAT_OFF;
                o32_off = RED_O32_OFF;
            } else if (c.is_hub()) {
                kind = K_HUB_STAT;
                a0 = STAT_RMS2;
                a1 = stat_slot;
                stat_off = HUB_STAT_OFF;
                o32_off = HUB_O32_OFF;
            }
            break;
        case K_QK_ROPE:
            if (c.lin < D_TP) kind = K_QK_ROPE;
            break;
        case K_ATTN1:
            if constexpr (ACTION_MODE == 0) {
                if (make_attn_head(c.x, c.y).active) {
                    kind = K_ATTN1;
                    a0 = active_kv;
                }
            } else if (c.lin < ATTN1_CORES) {
                const uint32_t s = c.lin / (B_CFG * N_HEADS_TP);
                if (s < n_active_splits) {
                    kind = K_ATTN1;
                    a0 = active_kv;
                    a1 = s;
                    a2 = n_active_splits;
                }
            }
            break;
        case K_O1:
        case K_O2:
        case K_FF2:
            if (c.is_owner()) {
                kind = o.kind;
                a0 = is_first;
                a1 = ar_slot;
            } else if (c.is_reducer()) {
                kind = K_REDUCE_L1;
                stat_off = RED_STAT_OFF;
                o32_off = RED_O32_OFF;
            } else if (c.is_hub()) {
                kind = K_HUB_STAT;
                a0 = STAT_LN;
                stat_off = HUB_STAT_OFF;
                o32_off = HUB_O32_OFF;
            }
            break;
        case K_Q2:
            if (c.lin < D_TP) {
                kind = K_Q2;
            } else if (c.is_red_tp()) {
                kind = K_REDUCE_L1;
                stat_off = RED_STAT_OFF;
                o32_off = RED_O32_OFF;
            } else if (c.is_hub()) {
                kind = K_HUB_STAT;
                a0 = STAT_RMS1;
                a1 = stat_slot;
                stat_off = HUB_STAT_OFF;
                o32_off = HUB_O32_OFF;
            }
            break;
        case K_Q2_NORM:
            if (c.lin < D_TP) kind = K_Q2_NORM;
            break;
        case K_ATTN2:
            if constexpr (ACTION_MODE == 0) {
                if (make_attn_head(c.x, c.y).active) kind = K_ATTN2;
            } else if (c.lin < ATTN2_CORES) {
                kind = K_ATTN2;
            }
            break;
        case K_FF1:
            if (c.is_owner()) {
                kind = K_FF1;
                a0 = ff1_ncols_tp(c.lin);
            }
            break;
        case K_OUT:
            if (c.lin < KIN_T) {
                kind = K_OUT;
                a0 = is_first | (((pass + 1 == num_steps) ? 1u : 0u) << 1);
                a1 = delta_bits;
                a2 = g_pos_bits;
                a3 = g_neg_bits;
            }
            break;
        default: break;
    }

    d[OD_KIND] = kind;
    d[OD_LAYER] = o.layer;
    d[OD_STEP] = pass;
    d[OD_ARG0] = a0;
    d[OD_ARG1] = a1;
    d[OD_ARG2] = a2;
    d[OD_ARG3] = a3;
    const uint32_t off[OA_N] = {L.w,  L.s16,  L.s32,  L.x32,  stat_off, L.q,   L.kv,   L.peer, L.part, L.tmp,
                                L.ss, L.m,    L.oacc, L.ocur, L.macc,   L.lacc, L.mcur, L.o16,  o32_off, L.o8};
    for (uint32_t i = 0; i < OA_N; ++i) d[OD_A + i] = A + off[i];
    if (kind == K_ATTN1) {
        for (uint32_t i = 0; i < 5; ++i) d[OD_KVB + i] = kv_bits[i];
    }
    cb_push_back(CB_OPD, 1);
}

struct NState {
    uint32_t stat = 0;
    uint32_t peer = 0;
    uint32_t kb_ready0 = 0;
    uint32_t kb_ready1 = 0;
    uint32_t h1_prod[ACT_SLOTS] = {0, 0, 0};
    uint32_t h1_done[ACT_SLOTS] = {0, 0, 0};
    uint32_t h1_free = 0;
    uint32_t kv_rdy[2] = {0, 0};
    uint32_t kv_free[2] = {0, 0};
    uint32_t split_rdy = 0;
    uint32_t ar_seq = 0;
    uint32_t stat_seq = 0;
};

FORCE_INLINE uint32_t prod_sem(uint32_t stg) {
    return (stg == 0u) ? S_KB_PROD0 : ((stg == 1u) ? S_KB_PROD1 : S_KB_PROD2);
}
FORCE_INLINE uint32_t done_sem(uint32_t slot) {
    return (slot == 0u) ? S_KB_DONE0 : ((slot == 1u) ? S_KB_DONE1 : S_KB_DONE2);
}
FORCE_INLINE void skip_kb_ready(NState& st, uint32_t n_kb) {
    st.kb_ready0 += (n_kb + 1u) >> 1;
    st.kb_ready1 += n_kb >> 1;
}

// Hub 1 (NCRISC, NoC-0): owns ALL ODD K-blocks -> rows y=0..8 CB_ACT[q % 3]!
LVA_NOINL void run_hub1_kb_ncrisc(
    const Core& c, uint32_t act_base, uint32_t n_kb, uint32_t kb_w, uint32_t n_consumers, NState& st) {
    const uint32_t slot_bytes = kb_w * MT * T8;
    const uint32_t n_odd = n_kb >> 1;
    const uint32_t oy0 = (c.nocy[0] < c.nocy[GRID_Y - 2]) ? c.nocy[0] : c.nocy[GRID_Y - 2];
    const uint32_t oy1 = (c.nocy[0] < c.nocy[GRID_Y - 2]) ? c.nocy[GRID_Y - 2] : c.nocy[0];
    constexpr uint32_t OWNER_MCAST_N = (GRID_Y - 1) * NCOL;

    for (uint32_t m = 0; m < n_odd; ++m) {
        const uint32_t q = (m << 1) | 1u;
        const uint32_t cslot = q % ACT_SLOTS;
        if (q >= ACT_SLOTS) {
            st.h1_done[cslot] += n_consumers;
            wait_ge(done_sem(cslot), st.h1_done[cslot]);
        }
        const uint32_t stg = m % ACT_SLOTS;
        st.h1_prod[stg] += kb_w;
        wait_ge(prod_sem(stg), st.h1_prod[stg]);
        const uint32_t src_addr = act_base + stg * slot_bytes;
        const uint32_t dst_addr = act_base + cslot * slot_bytes;
        st.kb_ready1 += 1;
        noc_async_write_multicast(
            src_addr, mcast_addr(c.gx0, oy0, c.gx1, oy1, dst_addr), slot_bytes, OWNER_MCAST_N, true);
        noc_async_writes_flushed();
        *s_ptr(S_SRC_KBR) = st.kb_ready1;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_KBR), mcast_addr(c.gx0, oy0, c.gx1, oy1, s_addr(S_KB_READY1)), OWNER_MCAST_N);
        noc_async_writes_flushed();
        if (m + ACT_SLOTS < n_odd) {
            st.h1_free += 1;
            *s_ptr(S_SRC_KBF) = st.h1_free;
            noc_semaphore_set_multicast(
                s_addr(S_SRC_KBF), mcast_addr(c.gx0, oy0, c.gx1, oy1, s_addr(S_H1_FREE)), OWNER_MCAST_N);
            noc_async_writes_flushed();
        }
    }
}

FORCE_INLINE void rd_we_item(
    const Core& c,
    uint32_t wl_arg,
    uint32_t reg_off,
    uint32_t n_cols_reg,
    uint32_t quads,
    uint32_t rank,
    bool is_ff1,
    uint32_t iq,
    uint32_t ij,
    uint32_t item_bytes,
    uint32_t l1) {
    uint32_t roff = reg_off, nc = n_cols_reg, qd = quads, rk = rank, jj = ij;
    if (is_ff1 && ij >= FF1_BASE_COLS) {
        roff = OFF_FF1_REM;
        nc = 1u;
        qd = QUADS_FF1_REM;
        rk = c.rank_ffrem;
        jj = 0u;
    }
    const uint32_t bank = c.banks[(rk + iq + jj) & 3u];
    const uint32_t slot = (iq * nc + jj) * qd + (rk >> 2);
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, cra(wl_arg) + roff + slot * item_bytes), l1, item_bytes);
}

LVA_NOINL void feed_kouter_trid(
    const Core& c,
    uint32_t act_base,
    uint32_t w_addr,
    uint32_t wl_arg,
    uint32_t reg_off,
    uint32_t n_kb,
    uint32_t kb_w,
    uint32_t cols_per_q,
    uint32_t n_cols_reg,
    uint32_t quads,
    uint32_t rank,
    bool is_ff1,
    uint32_t s16_n,
    NState& st) {
    const uint32_t item_bytes = kb_w * T8;
    cb_point(CB_ACT, act_base, ACT_SLOTS * kb_w * MT, T8);
    cb_point(CB_W8, w_addr, W_SLOTS * kb_w, T8);

    const uint32_t n_items = n_kb * cols_per_q;
    uint32_t issued = 0, pushed = 0;
    uint32_t iq = 0, ij = 0;
    uint32_t i_slot = 0, p_slot = 0;
    uint32_t free_est = W_SLOTS * kb_w;

    auto top_up = [&]() {
        while (issued < n_items && (issued - pushed) < W_SLOTS) {
            if (free_est < kb_w) {
                const uint32_t f = cb_free(CB_W8);
                const uint32_t inflight_t = (issued - pushed) * kb_w;
                if (f <= inflight_t) break;
                free_est = f - inflight_t;
                if (free_est < kb_w) break;
            }
            noc_async_read_set_trid(i_slot + 1u);
            rd_we_item(c, wl_arg, reg_off, n_cols_reg, quads, rank, is_ff1, iq, ij, item_bytes, w_addr + i_slot * item_bytes);
            free_est -= kb_w;
            ++issued;
            if (++i_slot == W_SLOTS) i_slot = 0;
            if (++ij == cols_per_q) {
                ij = 0;
                ++iq;
            }
        }
    };

    top_up();
    if (s16_n) {
        noc_async_read_barrier_with_trid(W_SLOTS + 1u);
        cb_push_back(CB_S16, s16_n);
    }

    for (uint32_t q = 0; q < n_kb; ++q) {
        if (q & 1u) {
            st.kb_ready1 += 1;
            wait_ge(S_KB_READY1, st.kb_ready1);
        } else {
            st.kb_ready0 += 1;
            wait_ge(S_KB_READY0, st.kb_ready0);
        }
        cb_reserve_back(CB_ACT, kb_w * MT);
        cb_push_back(CB_ACT, kb_w * MT);
        for (uint32_t j = 0; j < cols_per_q; ++j) {
            while (issued == pushed) top_up();
            noc_async_read_barrier_with_trid(p_slot + 1u);
            cb_reserve_back(CB_W8, kb_w);
            cb_push_back(CB_W8, kb_w);
            ++pushed;
            if (++p_slot == W_SLOTS) p_slot = 0;
            top_up();
        }
    }
    noc_async_read_set_trid(0);
}

LVA_NOINL void feed_kouter_grouped3(
    const Core& c,
    uint32_t act_base,
    uint32_t w_addr,
    uint32_t wl_arg,
    uint32_t reg_off,
    uint32_t cols_per_q,
    uint32_t n_cols_reg,
    uint32_t quads,
    uint32_t rank,
    bool is_ff1,
    uint32_t s16_n,
    NState& st) {
    cb_point(CB_ACT, act_base, ACT_SLOTS * K_BLOCK * MT, T8);
    cb_point(CB_W8, w_addr, W_SLOTS * K_BLOCK, T8);

    const uint32_t n_items = N_KB_D * cols_per_q;
    uint32_t issued = 0, pushed = 0;
    uint32_t ig = 0, ij = 0, iql = 0;
    uint32_t i_slot = 0, p_slot = 0;
    uint32_t free_est = W_SLOTS * K_BLOCK;

    auto top_up = [&]() {
        while (issued < n_items && (issued - pushed) < W_SLOTS) {
            if (free_est < K_BLOCK) {
                const uint32_t f = cb_free(CB_W8);
                const uint32_t inflight_t = (issued - pushed) * K_BLOCK;
                if (f <= inflight_t) break;
                free_est = f - inflight_t;
                if (free_est < K_BLOCK) break;
            }
            const uint32_t iq = ig * 3u + iql;
            noc_async_read_set_trid(i_slot + 1u);
            rd_we_item(c, wl_arg, reg_off, n_cols_reg, quads, rank, is_ff1, iq, ij, KB_ITEM_BYTES, w_addr + i_slot * KB_ITEM_BYTES);
            free_est -= K_BLOCK;
            ++issued;
            if (++i_slot == W_SLOTS) i_slot = 0;
            if (++iql == 3u) {
                iql = 0;
                if (++ij == cols_per_q) {
                    ij = 0;
                    ++ig;
                }
            }
        }
    };

    top_up();
    if (s16_n) {
        noc_async_read_barrier_with_trid(W_SLOTS + 1u);
        cb_push_back(CB_S16, s16_n);
    }

    for (uint32_t g = 0; g < 2u; ++g) {
        for (uint32_t j = 0; j < cols_per_q; ++j) {
            for (uint32_t ql = 0; ql < 3u; ++ql) {
                if (j == 0) {
                    const uint32_t q = g * 3u + ql;
                    if (q & 1u) {
                        st.kb_ready1 += 1;
                        wait_ge(S_KB_READY1, st.kb_ready1);
                    } else {
                        st.kb_ready0 += 1;
                        wait_ge(S_KB_READY0, st.kb_ready0);
                    }
                    cb_reserve_back(CB_ACT, K_BLOCK * MT);
                    cb_push_back(CB_ACT, K_BLOCK * MT);
                }
                while (issued == pushed) top_up();
                noc_async_read_barrier_with_trid(p_slot + 1u);
                cb_reserve_back(CB_W8, K_BLOCK);
                cb_push_back(CB_W8, K_BLOCK);
                ++pushed;
                if (++p_slot == W_SLOTS) p_slot = 0;
                top_up();
            }
        }
    }
    noc_async_read_set_trid(0);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    noc_async_read(get_noc_addr_from_bank_id<true>(0, cra(C_CTRL)), cbase(CB_SYNC) + S_CTRL_OFF, CTRL_BYTES);
    cb_reserve_back(CB_CONST, CST_N);
    const uint32_t aconst = get_write_ptr(CB_CONST);
    for (uint32_t i = 0; i < CST_N; ++i) rdp(C_CONST, T16, i, aconst + i * T16);
    noc_async_read_barrier();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    cb_push_back(CB_CONST, CST_N);
    asm volatile("fence" ::: "memory");
    *s_ptr(S_CTRL_RDY) = 1;

    volatile tt_l1_ptr uint32_t* ctrl = ctrl_ptr();
    const uint32_t num_steps = ctrl[CTRL_NUM_STEPS];
    const uint32_t do_pred_kv = KV_COMMIT ? 0u : ctrl[CTRL_DO_PRED_KV];
    const uint32_t total_passes = KV_COMMIT ? 1u : (num_steps + do_pred_kv);
    const uint32_t is_first_base = ctrl[CTRL_IS_FIRST];
    const uint32_t g_pos_bits = ctrl[CTRL_G_POS_BITS];
    const uint32_t g_neg_bits = ctrl[CTRL_G_NEG_BITS];

    const uint32_t A = cbase(CB_ARENA);
    const uint32_t act_base = cbase(CB_ACT);
    const uint32_t stat_mc_base = cbase(CB_STAT_MC);

    lva_tp_fab::LvaArNcriscState ar_st;
    if (c.is_sender()) {
        lva_tp_fab::lva_ar_ncrisc_init(ar_st, TP_SIZE, MY_COORD, c.sender_k, NCOL);
    }

    NState st;
    uint32_t k = 0;

    for (uint32_t pass = 0; pass < total_passes; ++pass) {
        const bool is_pred_pass = (!KV_COMMIT) && (pass == num_steps);
        const bool skip_out = (KV_COMMIT != 0) || is_pred_pass;
        const uint32_t n_ops = skip_out ? N_OPS_KVONLY : N_OPS_FULL;
        const uint32_t is_first = (is_pred_pass || KV_COMMIT) ? 0u : is_first_base;
        const uint32_t active_kv = is_pred_pass ? ctrl[CTRL_PRED_ACTIVE_KV] : ctrl[CTRL_ACTIVE_KV];
        const uint32_t delta_bits = skip_out ? 0u : ctrl[CTRL_DELTA0 + pass];
        uint32_t kv_bits[5];
        const uint32_t kvb_off = is_pred_pass ? CTRL_PRED_KV_BITS0 : CTRL_KV_BITS0;
        for (uint32_t i = 0; i < 5; ++i) kv_bits[i] = ctrl[kvb_off + i];
        uint8_t valid_kt[MAX_KV_TILES];
        uint32_t n_valid_kv = 0;
        for (uint32_t kt = 0; kt < active_kv; ++kt) {
            if (kv_code(kv_bits, kt) != 0) valid_kt[n_valid_kv++] = (uint8_t)kt;
        }
        const uint32_t n_kv_chunks = (n_valid_kv + KV_CHUNK - 1u) / KV_CHUNK;
        const uint32_t n_active_splits = (n_kv_chunks < ACT_SPLITS) ? n_kv_chunks : ACT_SPLITS;

        for (uint32_t op = 0; op < n_ops; ++op, ++k) {
            const Op o = describe(op);
            const Lay L = layout(o);
            const bool is_ar_op = (o.kind == K_O1 || o.kind == K_O2 || o.kind == K_FF2);
            const bool is_rms_op = (o.kind == K_QKV1 || o.kind == K_Q2);
            if (is_ar_op) ++st.ar_seq;
            if (is_rms_op) ++st.stat_seq;
            const uint32_t ar_slot = st.ar_seq & 1u;
            const uint32_t stat_slot = st.stat_seq & 1u;

            share_oplay(o, L, k);
            push_opd(o, L, c, A, pass, num_steps, is_first, active_kv, n_active_splits, kv_bits,
                     delta_bits, g_pos_bits, g_neg_bits, ar_slot, stat_slot);

            switch (o.kind) {
                case K_IN:
                    if (c.is_owner()) {
                        const uint32_t n = c.lin;
                        const uint32_t x_arg = (pass == 0) ? C_NOISE : C_XT;
                        cb_point(CB_X32, A + L.x32, MT_S * KIN_T, T32);
                        cb_point(CB_W16, A + L.w, KIN_T, T16);
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_reserve_back(CB_X32, MT_S * KIN_T);
                        cb_reserve_back(CB_W16, KIN_T);
                        cb_reserve_back(CB_S16, 1);
                        const uint32_t ax = get_write_ptr(CB_X32);
                        for (uint32_t i = 0; i < MT_S * KIN_T; ++i) rdp(x_arg, T32, i, ax + i * T32);
                        rd_bank(C_WIN, 0, n, KIN_T * T16, get_write_ptr(CB_W16));
                        rdp(C_BIN, T16, n, get_write_ptr(CB_S16));
                        noc_async_read_barrier();
                        cb_push_back(CB_X32, MT_S * KIN_T);
                        cb_push_back(CB_W16, KIN_T);
                        cb_push_back(CB_S16, 1);
                    } else if (c.is_reducer()) {
                        cb_point(CB_S32, A + RED_STAT_OFF, OWN_PER_RED, T32);
                        cb_reserve_back(CB_S32, OWN_PER_RED);
                        st.stat += OWN_PER_RED;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_S32, OWN_PER_RED);
                    } else if (c.is_hub()) {
                        cb_point(CB_S32, A + HUB_STAT_OFF, N_REDUCERS, T32);
                        cb_reserve_back(CB_S32, N_REDUCERS);
                        st.stat += N_REDUCERS;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_S32, N_REDUCERS);
                    }
                    break;

                case K_NORM:
                    if (c.is_owner()) {
                        cb_point(CB_STAT_MC, stat_mc_base, 2 * MT, T32);
                        cb_reserve_back(CB_STAT_MC, 2 * MT);
                        cb_push_back(CB_STAT_MC, 2 * MT);
                        if (o.sub_mode != NORM_2_PLAIN) {
                            cb_point(CB_S16, A + L.s16, 1, T16);
                            cb_reserve_back(CB_S16, 1);
                            rdp(C_MOD_TAB, T16, mod_page(pass, o.layer, c.lin), get_write_ptr(CB_S16));
                            noc_async_read_barrier();
                            cb_push_back(CB_S16, 1);
                        }
                    }
                    break;

                case K_QKV1:
                    if (c.lin < D_TP) {
                        const uint32_t n = c.lin;
                        cb_point(CB_S16, A + L.s16, 2, T16);
                        cb_reserve_back(CB_S16, 2);
                        const uint32_t as = get_write_ptr(CB_S16);
                        noc_async_read_set_trid(W_SLOTS + 1u);
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 0), as + 0 * T16);  // b_q1
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 1), as + 1 * T16);  // b_k1
                        if constexpr (MT > 2) {
                            feed_kouter_grouped3(
                                c, act_base, A + L.w, C_WL0 + o.layer, OFF_QKV1_QK, 2, 2, QUADS_QK, c.rank_qk, false, 2u, st);
                        } else {
                            feed_kouter_trid(
                                c, act_base, A + L.w, C_WL0 + o.layer, OFF_QKV1_QK, N_KB_D, K_BLOCK, 2, 2, QUADS_QK, c.rank_qk, false, 2u, st);
                        }
                    } else if (c.lin < 2u * D_TP) {
                        const uint32_t n = c.lin;
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_reserve_back(CB_S16, 1);
                        noc_async_read_set_trid(W_SLOTS + 1u);
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 2), get_write_ptr(CB_S16));  // b_v1
                        feed_kouter_trid(
                            c, act_base, A + L.w, C_WL0 + o.layer, OFF_QKV1_V, N_KB_D, K_BLOCK, 1, 1, QUADS_V, c.rank_v, false, 1u, st);
                    } else if (c.is_hub1()) {
                        run_hub1_kb_ncrisc(c, act_base, N_KB_D, K_BLOCK, 2u * D_TP, st);
                    } else if (c.is_red_tp()) {
                        if (c.in_mcast_rows()) skip_kb_ready(st, N_KB_D);
                        cb_point(CB_S32, A + RED_STAT_OFF, OWN_PER_RED, T32);
                        cb_reserve_back(CB_S32, OWN_PER_RED);
                        st.stat += OWN_PER_RED;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_S32, OWN_PER_RED);
                    } else if (c.is_hub()) {
                        // Phase 1: wait for N_RED_TP local reducers
                        cb_point(CB_S32, A + HUB_STAT_OFF, N_RED_TP, T32);
                        cb_reserve_back(CB_S32, N_RED_TP);
                        st.stat += N_RED_TP;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_S32, N_RED_TP);
                        // Phase 2: wait for cross-chip 1-packet RMS stat exchange to land in HUB_PEER_STAT_OFF!
                        constexpr uint32_t STAT_EXPECT = (TP_SIZE == 2u) ? 1u : 2u;
                        wait_ge(S_STAT_AR_GO, STAT_EXPECT * st.stat_seq);
                        const uint32_t peer_base = A + HUB_PEER_STAT_OFF + stat_slot * TP_SIZE * T32;
                        cb_point(CB_S32, peer_base, TP_SIZE, T32);
                        cb_reserve_back(CB_S32, TP_SIZE);
                        cb_push_back(CB_S32, TP_SIZE);
                    } else if (c.in_mcast_rows()) {
                        skip_kb_ready(st, N_KB_D);
                    }
                    break;

                case K_QK_ROPE:
                    if (c.lin < D_TP) {
                        const uint32_t n = c.lin;
                        const uint32_t d = n & 3u;
                        const uint32_t n16 = 2 + 2 * MT_S;
                        cb_point(CB_STAT_MC, stat_mc_base, 2 * MT, T32);
                        cb_reserve_back(CB_STAT_MC, 2 * MT);
                        cb_push_back(CB_STAT_MC, 2 * MT);
                        cb_point(CB_S16, A + L.s16, n16, T16);
                        cb_reserve_back(CB_S16, n16);
                        const uint32_t as = get_write_ptr(CB_S16);
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 3), as + 0 * T16);
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 4), as + 1 * T16);
                        for (uint32_t r = 0; r < MT_S; ++r) {
                            rdp(C_COS, T16, r * HD_T + d, as + (2 + r) * T16);
                            rdp(C_SIN, T16, r * HD_T + d, as + (2 + MT_S + r) * T16);
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, n16);

                        cb_point(CB_PEER, A + L.peer, 2 * MT, T16);
                        cb_reserve_back(CB_PEER, 2 * MT);
                        st.peer += 1;
                        wait_ge(S_PEER, st.peer);
                        cb_push_back(CB_PEER, 2 * MT);
                    }
                    break;

                case K_ATTN1:
                    if constexpr (ACTION_MODE == 0) {
                        const AttnHead a = make_attn_head(c.x, c.y);
                        if (a.active) {
                            const uint32_t cfg = a.id / N_HEADS_TP;
                            const uint32_t h = a.id % N_HEADS_TP;
                            uint32_t sx[4], sy[4];
                            const bool vert = (a.x0 == a.x1);
                            for (uint32_t p = 0; p < 4u; ++p) {
                                sx[p] = c.nocx[vert ? a.x0 : (a.x0 + p)];
                                sy[p] = c.nocy[vert ? (a.y0 + p) : a.y0];
                            }

                            cb_point(CB_Q, A + L.q, HD_T, T16);
                            cb_point(CB_KV8, A + L.kv, 2 * KV8_SLOT_T, T8);
                            const auto acc_k = dram(C_K_CACHE, T8);
                            const auto acc_v = dram(C_V_CACHE, T8);

                            cb_reserve_back(CB_Q, HD_T);
                            const uint32_t aq = get_write_ptr(CB_Q);
                            for (uint32_t d = 0; d < HD_T; ++d) {
                                rdp(C_Q_BUF, T16, qbuf_page(cfg, h, a.rl, d), aq + d * T16);
                            }
                            noc_async_read_barrier();
                            cb_push_back(CB_Q, HD_T);

                            uint32_t g_chunk = 0;
                            for (uint32_t t0 = 0; t0 < n_valid_kv; t0 += KV_CHUNK) {
                                const uint32_t n_cur =
                                    (n_valid_kv - t0 < KV_CHUNK) ? (n_valid_kv - t0) : KV_CHUNK;
                                const uint32_t slot = g_chunk & 1u;
                                const uint32_t slot_addr = A + L.kv + slot * KV8_SLOT_T * T8;
                                if (g_chunk >= 2u) {
                                    while (cb_free(CB_KV8) < KV8_SLOT_T) {
                                    }
                                    const uint32_t fsem = slot ? S_KV_GO : S_KV_FREE;
                                    for (uint32_t kk = 1u; kk < 4u; ++kk) {
                                        const uint32_t dst = (a.rl + kk) & 3u;
                                        noc_semaphore_inc(get_noc_addr(sx[dst], sy[dst], s_addr(fsem)), 1);
                                    }
                                    st.kv_free[slot] += 3u;
                                    wait_ge(fsem, st.kv_free[slot]);
                                }

                                const uint32_t my_slice = slot_addr + a.rl * 2u * KV_CHUNK * T8;
                                const uint32_t rev = a.id & 1u;
                                for (uint32_t ir = 0; ir < n_cur; ++ir) {
                                    const uint32_t ik = rev ? (n_cur - 1u - ir) : ir;
                                    const uint32_t iv = (ik + 1u < n_cur) ? (ik + 1u) : 0u;
                                    noc_async_read_page(
                                        kv_page(o.layer, cfg, h, valid_kt[t0 + ik], a.rl),
                                        acc_k, my_slice + ik * T8);
                                    noc_async_read_page(
                                        kv_page(o.layer, cfg, h, valid_kt[t0 + iv], a.rl),
                                        acc_v, my_slice + (KV_CHUNK + iv) * T8);
                                }
                                noc_async_read_barrier();

                                for (uint32_t kk = 1u; kk < 4u; ++kk) {
                                    const uint32_t dst = (a.rl + kk) & 3u;
                                    noc_async_write(
                                        my_slice, get_noc_addr(sx[dst], sy[dst], my_slice),
                                        2u * KV_CHUNK * T8);
                                }
                                noc_async_write_barrier();
                                const uint32_t rsem = S_KV_RDY0 + slot;
                                for (uint32_t kk = 1u; kk < 4u; ++kk) {
                                    const uint32_t dst = (a.rl + kk) & 3u;
                                    noc_semaphore_inc(get_noc_addr(sx[dst], sy[dst], s_addr(rsem)), 1);
                                }
                                st.kv_rdy[slot] += 3u;
                                wait_ge(rsem, st.kv_rdy[slot]);

                                cb_reserve_back(CB_KV8, KV8_SLOT_T);
                                cb_push_back(CB_KV8, KV8_SLOT_T);
                                ++g_chunk;
                            }
                        }
                    } else if (c.lin < ATTN1_CORES) {
                        const uint32_t s = c.lin / (B_CFG * N_HEADS_TP);
                        const uint32_t bh = c.lin % (B_CFG * N_HEADS_TP);
                        if (s < n_active_splits) {
                            const uint32_t cfg = bh / N_HEADS_TP;
                            const uint32_t h = bh % N_HEADS_TP;
                            cb_point(CB_Q, A + L.q, HD_T, T16);
                            cb_point(CB_KV8, A + L.kv, 2 * KV8_SLOT_T, T8);
                            const auto acc_k = dram(C_K_CACHE, T8);
                            const auto acc_v = dram(C_V_CACHE, T8);

                            cb_reserve_back(CB_Q, HD_T);
                            const uint32_t aq = get_write_ptr(CB_Q);
                            for (uint32_t d = 0; d < HD_T; ++d) {
                                rdp(C_Q_BUF, T16, qbuf_page(cfg, h, 0, d), aq + d * T16);
                            }
                            noc_async_read_barrier();
                            cb_push_back(CB_Q, HD_T);

                            for (uint32_t ci = s; ci < n_kv_chunks; ci += n_active_splits) {
                                const uint32_t t0 = ci * KV_CHUNK;
                                const uint32_t n_cur =
                                    (n_valid_kv - t0 < KV_CHUNK) ? (n_valid_kv - t0) : KV_CHUNK;
                                cb_reserve_back(CB_KV8, KV8_SLOT_T);
                                const uint32_t akv = get_write_ptr(CB_KV8);
                                for (uint32_t i = 0; i < n_cur; ++i) {
                                    const uint32_t kt = valid_kt[t0 + i];
                                    for (uint32_t d = 0; d < HD_T; ++d) {
                                        const uint32_t pg = kv_page(o.layer, cfg, h, kt, d);
                                        noc_async_read_page(pg, acc_k, akv + (d * 2u * KV_CHUNK + i) * T8);
                                        noc_async_read_page(
                                            pg, acc_v, akv + ((d * 2u + 1u) * KV_CHUNK + i) * T8);
                                    }
                                }
                                noc_async_read_barrier();
                                cb_push_back(CB_KV8, KV8_SLOT_T);
                            }

                            if (s == 0 && n_active_splits > 1u) {
                                const uint32_t n_merge = (n_active_splits - 1u) * SPLIT_TILES;
                                cb_point(CB_S32, A + L.s32, n_merge, T32);
                                cb_reserve_back(CB_S32, n_merge);
                                st.split_rdy += (n_active_splits - 1u);
                                wait_ge(S_SPLIT_RDY, st.split_rdy);
                                cb_push_back(CB_S32, n_merge);
                            }
                        }
                    }
                    break;

                case K_O1:
                case K_O2:
                case K_FF2: {
                    const uint32_t n_kb = (o.kind == K_FF2) ? N_KB_F_TP : N_KB_O;
                    const uint32_t kb_w = (o.kind == K_FF2) ? K_BLOCK : K_BLOCK_O;
                    if (c.is_owner()) {
                        const uint32_t n = c.lin;
                        const bool has_gate = (o.kind != K_O2);
                        const uint32_t n16 = has_gate ? 2u : 1u;
                        const uint32_t b_idx = (o.kind == K_O1) ? 5u : ((o.kind == K_O2) ? 8u : 9u);
                        const uint32_t reg_off = (o.kind == K_O1) ? OFF_O1 : ((o.kind == K_O2) ? OFF_O2 : OFF_FF2);

                        cb_point(CB_S16, A + L.s16, n16, T16);
                        cb_reserve_back(CB_S16, n16);
                        const uint32_t as = get_write_ptr(CB_S16);
                        noc_async_read_set_trid(W_SLOTS + 1u);
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, b_idx), as);
                        if (has_gate) rdp(C_MOD_TAB, T16, mod_page(pass, o.layer, n), as + T16);
                        feed_kouter_trid(
                            c, act_base, A + L.w, C_WL0 + o.layer, reg_off, n_kb, kb_w, 1, 1, QUADS_ALL, c.rank_all, false, n16, st);

                        // Wait for Fabric AllReduce partials to land in AR_SANCTUARY_OFF[ar_slot], then push to TRISC!
                        wait_ge(S_AR_GO, st.ar_seq);
                        const uint32_t ar_base = A + AR_SANCTUARY_OFF + ar_slot * AR_SLOT_BYTES;
                        constexpr uint32_t AR_CB = AR_BFP8 ? CB_W8 : (AR_FP32 ? CB_S32 : CB_PEER);
                        cb_point(AR_CB, ar_base, TP_SIZE * MT, AR_TILE_BYTES);
                        cb_reserve_back(AR_CB, TP_SIZE * MT);
                        cb_push_back(AR_CB, TP_SIZE * MT);
                    } else if (c.is_sender()) {
                        // Wait for our 48 owners' local partials -> trid-8 gather into staging ring at A + 0!
                        wait_ge(S_AR_OWN_RDY, 48u * st.ar_seq);
                        const uint32_t my_ar = A + AR_SANCTUARY_OFF + ar_slot * AR_SLOT_BYTES + MY_COORD * AR_PART_BYTES;
                        lva_tp_fab::lva_ar_ncrisc_gather<NCOL, AR_PKTS_PER_OWN, AR_PKT_BYTES>(
                            ar_st, my_ar, A, c.nocx, c.nocy, s_ptr(S_AR_PROD), s_ptr(S_AR_CONS));
                    } else if (c.is_hub1()) {
                        run_hub1_kb_ncrisc(c, act_base, n_kb, kb_w, D_T, st);
                    } else if (c.is_reducer()) {
                        if (c.in_mcast_rows()) skip_kb_ready(st, n_kb);
                        cb_point(CB_S32, A + RED_STAT_OFF, OWN_PER_RED, T32);
                        cb_reserve_back(CB_S32, OWN_PER_RED);
                        st.stat += OWN_PER_RED;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_S32, OWN_PER_RED);
                    } else if (c.is_hub()) {
                        cb_point(CB_S32, A + HUB_STAT_OFF, N_REDUCERS, T32);
                        cb_reserve_back(CB_S32, N_REDUCERS);
                        st.stat += N_REDUCERS;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_S32, N_REDUCERS);
                    } else if (c.in_mcast_rows()) {
                        skip_kb_ready(st, n_kb);
                    }
                    break;
                }

                case K_Q2:
                    if (c.lin < D_TP) {
                        const uint32_t n = c.lin;
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_reserve_back(CB_S16, 1);
                        noc_async_read_set_trid(W_SLOTS + 1u);
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 6), get_write_ptr(CB_S16));
                        feed_kouter_trid(
                            c, act_base, A + L.w, C_WL0 + o.layer, OFF_Q2, N_KB_D, K_BLOCK, 1, 1, QUADS_QK, c.rank_qk, false, 1u, st);
                    } else if (c.is_hub1()) {
                        run_hub1_kb_ncrisc(c, act_base, N_KB_D, K_BLOCK, D_TP, st);
                    } else if (c.is_red_tp()) {
                        if (c.in_mcast_rows()) skip_kb_ready(st, N_KB_D);
                        cb_point(CB_S32, A + RED_STAT_OFF, OWN_PER_RED, T32);
                        cb_reserve_back(CB_S32, OWN_PER_RED);
                        st.stat += OWN_PER_RED;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_S32, OWN_PER_RED);
                    } else if (c.is_hub()) {
                        cb_point(CB_S32, A + HUB_STAT_OFF, N_RED_TP, T32);
                        cb_reserve_back(CB_S32, N_RED_TP);
                        st.stat += N_RED_TP;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_S32, N_RED_TP);

                        constexpr uint32_t STAT_EXPECT = (TP_SIZE == 2u) ? 1u : 2u;
                        wait_ge(S_STAT_AR_GO, STAT_EXPECT * st.stat_seq);
                        const uint32_t peer_base = A + HUB_PEER_STAT_OFF + stat_slot * TP_SIZE * T32;
                        cb_point(CB_S32, peer_base, TP_SIZE, T32);
                        cb_reserve_back(CB_S32, TP_SIZE);
                        cb_push_back(CB_S32, TP_SIZE);
                    } else if (c.in_mcast_rows()) {
                        skip_kb_ready(st, N_KB_D);
                    }
                    break;

                case K_Q2_NORM:
                    if (c.lin < D_TP) {
                        cb_point(CB_STAT_MC, stat_mc_base, 2 * MT, T32);
                        cb_reserve_back(CB_STAT_MC, MT);
                        cb_push_back(CB_STAT_MC, MT);
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_reserve_back(CB_S16, 1);
                        rdp(C_LVEC, T16, lvec_page(o.layer, c.lin, 7), get_write_ptr(CB_S16));
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, 1);
                    }
                    break;

                case K_ATTN2: {
                    bool do_a2 = false;
                    uint32_t cfg = 0, a2_h = 0, a2_rl = 0;
                    if constexpr (ACTION_MODE == 0) {
                        const AttnHead a = make_attn_head(c.x, c.y);
                        do_a2 = a.active;
                        cfg = a.id / N_HEADS_TP;
                        a2_h = a.id % N_HEADS_TP;
                        a2_rl = a.rl;
                    } else {
                        do_a2 = (c.lin < ATTN2_CORES);
                        cfg = c.lin / N_HEADS_TP;
                        a2_h = c.lin % N_HEADS_TP;
                        a2_rl = 0u;
                    }
                    if (do_a2) {
                        cb_point(CB_Q, A + L.q, HD_T, T16);
                        cb_point(CB_KV, A + L.kv, TXT_SLOT_T, T16);
                        cb_reserve_back(CB_Q, HD_T);
                        cb_reserve_back(CB_KV, TXT_SLOT_T);
                        const uint32_t aq = get_write_ptr(CB_Q);
                        const uint32_t akv = get_write_ptr(CB_KV);
                        for (uint32_t d = 0; d < HD_T; ++d) {
                            rdp(C_Q_BUF, T16, qbuf_page(cfg, a2_h, a2_rl, d), aq + d * T16);
                        }
                        for (uint32_t kt = 0; kt < TXT_KV_TILES; ++kt) {
                            for (uint32_t d = 0; d < HD_T; ++d) {
                                const uint32_t pg = txt_kv_page(o.layer, cfg, a2_h, kt, d);
                                rdp(C_K_TXT, T16, pg, akv + (kt * HD_T + d) * T16);
                                rdp(C_V_TXT, T16, pg, akv + ((TXT_KV_TILES + kt) * HD_T + d) * T16);
                            }
                            rdp(C_TXT_MASK, T16, cfg * TXT_KV_TILES + kt,
                                akv + (2 * TXT_KV_TILES * HD_T + kt) * T16);
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_Q, HD_T);
                        cb_push_back(CB_KV, TXT_SLOT_T);
                    }
                    break;
                }

                case K_FF1:
                    if (c.is_owner()) {
                        const uint32_t n = c.lin;
                        const uint32_t nc = ff1_ncols_tp(n);
                        cb_point(CB_S16, A + L.s16, nc, T16);
                        cb_reserve_back(CB_S16, nc);
                        const uint32_t as = get_write_ptr(CB_S16);
                        noc_async_read_set_trid(W_SLOTS + 1u);
                        for (uint32_t j = 0; j < nc; ++j) {
                            rdp(C_LVEC, T16, lvec_page(o.layer, n, 10 + j), as + j * T16);
                        }
                        if constexpr (MT > 2) {
                            feed_kouter_grouped3(
                                c, act_base, A + L.w, C_WL0 + o.layer, OFF_FF1_BASE, nc, FF1_BASE_COLS, QUADS_ALL, c.rank_all, true, nc, st);
                        } else {
                            feed_kouter_trid(
                                c, act_base, A + L.w, C_WL0 + o.layer, OFF_FF1_BASE, N_KB_D, K_BLOCK, nc, FF1_BASE_COLS, QUADS_ALL, c.rank_all, true, nc, st);
                        }
                    } else if (c.is_hub1()) {
                        run_hub1_kb_ncrisc(c, act_base, N_KB_D, K_BLOCK, D_T, st);
                    } else if (c.in_mcast_rows()) {
                        skip_kb_ready(st, N_KB_D);
                    }
                    break;

                case K_OUT:
                    if (c.lin < KIN_T) {
                        const uint32_t col = c.lin;
                        const uint32_t n16 = ACTION_MODE ? 2u : 1u;
                        cb_point(CB_S16, A + L.s16, n16, T16);
                        cb_point(CB_S32, A + L.s32, MT_S, T32);
                        cb_reserve_back(CB_S16, n16);
                        cb_reserve_back(CB_S32, MT_S);
                        const uint32_t as = get_write_ptr(CB_S16);
                        rdp(C_BOUT, T16, col, as);
                        if (ACTION_MODE) rdp(C_ACT_MASK, T16, 0, as + T16);
                        const uint32_t x_arg = (pass == 0) ? C_NOISE : C_XT;
                        const uint32_t ax = get_write_ptr(CB_S32);
                        for (uint32_t r = 0; r < MT_S; ++r) rdp(x_arg, T32, r * KIN_T + col, ax + r * T32);
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, n16);
                        cb_push_back(CB_S32, MT_S);

                        cb_point(CB_ACT, act_base, ACT_SLOTS * K_BLOCK * MT, T8);
                        cb_point(CB_W16, A + L.w, 2 * K_BLOCK, T16);
                        for (uint32_t q = 0; q < N_KB_D; ++q) {
                            cb_reserve_back(CB_W16, K_BLOCK);
                            rd_bank(C_WOUT, 0, q * KIN_T + col, K_BLOCK * T16, get_write_ptr(CB_W16));
                            if (q & 1u) {
                                st.kb_ready1 += 1;
                                wait_ge(S_KB_READY1, st.kb_ready1);
                            } else {
                                st.kb_ready0 += 1;
                                wait_ge(S_KB_READY0, st.kb_ready0);
                            }
                            cb_reserve_back(CB_ACT, K_BLOCK * MT);
                            cb_push_back(CB_ACT, K_BLOCK * MT);
                            noc_async_read_barrier();
                            cb_push_back(CB_W16, K_BLOCK);
                        }
                    } else if (c.is_hub1()) {
                        run_hub1_kb_ncrisc(c, act_base, N_KB_D, K_BLOCK, KIN_T, st);
                    } else if (c.in_mcast_rows()) {
                        skip_kb_ready(st, N_KB_D);
                    }
                    break;
                default: break;
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            *s_ptr(S_NCDONE) = k + 1;
            wait_ge(S_GO, k + 1);
        }
    }
    push_done();
    noc_async_full_barrier();
}
