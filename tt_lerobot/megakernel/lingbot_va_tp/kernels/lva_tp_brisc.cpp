// SPDX-License-Identifier: Apache-2.0
//
// LingBot-VA Multi-Chip Tensor-Parallel (TP=2 & TP=4) — BRISC (NoC 1):
//   - Boot barrier + EDM Fabric sender connection open/HELLO/close on Row-9 Senders
//   - 3-Slot 2-Hub Dual-NoC K-block multicast (handles odd n_kb=3/7 & K_BLOCK_O=8 for TP=4!)
//   - Zero-DRAM L1-to-L1 Fabric AllReduce after K_O1, K_O2, K_FF2 -> Hub S_AR_GO multicast!
//   - 1-packet (2048 B) Hub RMS-stat exchange after K_QKV1 & K_Q2 -> exact full-width RMSNorm(3072)!
#include "api/dataflow/dataflow_api.h"
#include "lva_tp_defs.hpp"
#include "lva_tp_fabric.hpp"

using namespace lva;
using namespace lvd_tp;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }
LVA_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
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
    bool is_hub() const { return lin == HUB_LIN; }
    bool is_hub1() const { return lin == HUB1_LIN; }
    bool is_owner() const { return lin < D_T; }
    bool is_reducer() const { return lin >= RED_BASE && lin < RED_BASE + N_REDUCERS; }
    bool is_red_tp() const { return lin >= RED_BASE && lin < RED_BASE + N_RED_TP; }
    bool is_sender() const { return sender_k < N_SENDERS; }
    bool in_mcast_rows() const { return y < GRID_Y - 1u; }
    uint32_t nocx_of(uint32_t l) const { return nocx[l % NCOL]; }
    uint32_t nocy_of(uint32_t l) const { return nocy[l / NCOL]; }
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
}

constexpr uint32_t OP_WORDS = sizeof(Op) / 4;
constexpr uint32_t LAY_WORDS = sizeof(Lay) / 4;

FORCE_INLINE void take_oplay(Op& o, Lay& L, uint32_t k) {
    wait_ge(S_OPK, k + 1);
    volatile tt_l1_ptr uint32_t* d = share_ptr();
    uint32_t* s = reinterpret_cast<uint32_t*>(&o);
    for (uint32_t i = 0; i < OP_WORDS; ++i) s[i] = d[i];
    s = reinterpret_cast<uint32_t*>(&L);
    for (uint32_t i = 0; i < LAY_WORDS; ++i) s[i] = d[OP_WORDS + i];
}

LVA_OS void boot(const Core& c) {
    for (uint32_t w = 0; w < S_N_WORDS; ++w) *s_ptr(w) = 0;
    // Zero compact stat landing tiles once at boot on Reducers & Hub (including double-buffered HUB_PEER_STAT_OFF!)
    if (c.is_reducer() || c.is_hub()) {
        const uint32_t A = cbase(CB_ARENA);
        const uint32_t n_words = (c.is_reducer() ? OWN_PER_RED : N_REDUCERS) * (T32 >> 2);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A);
        for (uint32_t i = 0; i < n_words; ++i) p[i] = 0;
        if (c.is_hub()) {
            const uint32_t pw = (2u * TP_SIZE) * (T32 >> 2);
            volatile tt_l1_ptr uint32_t* pp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + HUB_PEER_STAT_OFF);
            for (uint32_t i = 0; i < pw; ++i) pp[i] = 0;
        }
        asm volatile("fence" ::: "memory");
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

struct BState {
    uint32_t prod[ACT_SLOTS] = {0, 0, 0};
    uint32_t done[ACT_SLOTS] = {0, 0, 0};
    uint32_t ready0 = 0;
    uint32_t h0_free = 0;
    uint32_t h1_free = 0;
    uint32_t ar_seq = 0;
    uint32_t stat_seq = 0;
};

FORCE_INLINE uint32_t prod_sem(uint32_t stg) {
    return (stg == 0u) ? S_KB_PROD0 : ((stg == 1u) ? S_KB_PROD1 : S_KB_PROD2);
}
FORCE_INLINE uint32_t done_sem(uint32_t slot) {
    return (slot == 0u) ? S_KB_DONE0 : ((slot == 1u) ? S_KB_DONE1 : S_KB_DONE2);
}

LVA_NOINL void send_kb_to_hub(
    const Core& c, uint32_t src_l1, uint32_t act_base, uint32_t q, uint32_t kb_w, uint32_t k_col) {
    const bool odd = (q & 1u) != 0;
    const uint32_t stg = (q >> 1) % ACT_SLOTS;
    const uint32_t hx = odd ? c.nocx_of(HUB1_LIN) : c.hubx;
    const uint32_t hy = odd ? c.nocy_of(HUB1_LIN) : c.huby;
    const uint32_t dst_l1 = act_base + (stg * kb_w + k_col) * MT * T8;
    noc_async_write(src_l1, get_noc_addr(hx, hy, dst_l1), MT * T8);
    noc_async_write_barrier();
    inc_w(hx, hy, prod_sem(stg));
}

LVA_HOT void run_kb_brisc(
    const Core& c,
    uint32_t act_base,
    uint32_t xloc_base,
    uint32_t ff_base,
    uint32_t n_kb,
    uint32_t kb_w,
    uint32_t n_prod,
    uint32_t n_consumers,
    bool from_ff,
    BState& st) {
    if (c.is_hub1() || c.is_sender()) {
        return;  // Row-9 Hub1 runs on NCRISC; Row-9 Senders are excluded from rows y=0..8 multicast!
    }
    const uint32_t n_even = (n_kb + 1u) >> 1;
    const uint32_t n_odd = n_kb >> 1;
    if (c.is_hub()) {
        const uint32_t slot_bytes = kb_w * MT * T8;
        const uint32_t oy0 = (c.nocy[0] < c.nocy[GRID_Y - 2]) ? c.nocy[0] : c.nocy[GRID_Y - 2];
        const uint32_t oy1 = (c.nocy[0] < c.nocy[GRID_Y - 2]) ? c.nocy[GRID_Y - 2] : c.nocy[0];
        constexpr uint32_t OWNER_MCAST_N = (GRID_Y - 1) * NCOL;
        for (uint32_t m = 0; m < n_even; ++m) {
            const uint32_t q = m << 1;
            const uint32_t cslot = q % ACT_SLOTS;
            if (q >= ACT_SLOTS) {
                st.done[cslot] += n_consumers;
                wait_ge(done_sem(cslot), st.done[cslot]);
            }
            const uint32_t stg = m % ACT_SLOTS;
            st.prod[stg] += kb_w;
            wait_ge(prod_sem(stg), st.prod[stg]);
            const uint32_t src_addr = act_base + stg * slot_bytes;
            const uint32_t dst_addr = act_base + cslot * slot_bytes;
            st.ready0 += 1;
            noc_async_write_multicast(
                src_addr, mcast_addr(c.gx0, oy0, c.gx1, oy1, dst_addr), slot_bytes, OWNER_MCAST_N, true);
            noc_async_writes_flushed();
            *s_ptr(S_SRC_KBR) = st.ready0;
            noc_semaphore_set_multicast(
                s_addr(S_SRC_KBR), mcast_addr(c.gx0, oy0, c.gx1, oy1, s_addr(S_KB_READY0)), OWNER_MCAST_N);
            noc_async_writes_flushed();
            if (m + ACT_SLOTS < n_even) {
                st.h0_free += 1;
                *s_ptr(S_SRC_KBF) = st.h0_free;
                noc_semaphore_set_multicast(
                    s_addr(S_SRC_KBF), mcast_addr(c.gx0, oy0, c.gx1, oy1, s_addr(S_H0_FREE)), OWNER_MCAST_N);
                noc_async_writes_flushed();
            }
        }
        return;
    }

    const bool is_cons = (c.lin < n_consumers);
    const bool is_prod = (c.lin < n_prod);
    const uint32_t my_grp = c.lin / kb_w;
    const uint32_t k_col = c.lin % kb_w;
    const uint32_t h1x = c.nocx_of(HUB1_LIN), h1y = c.nocy_of(HUB1_LIN);
    auto src_for = [&](uint32_t q) -> uint32_t {
        return from_ff ? (ff_base + (q / N_KB_D) * MT * T8) : xloc_base;
    };
    auto produces = [&](uint32_t q) -> bool {
        if (!is_prod) return false;
        if (!from_ff) return (q == my_grp);
        return ((q % N_KB_D) == my_grp) && ((q / N_KB_D) < ff1_ncols_tp(c.lin));
    };

    const uint16_t ack0 = is_cons ? cb_acked(CB_ACT) : 0;
    const uint32_t h0_base = st.h0_free;
    const uint32_t h1_base = st.h1_free;

    for (uint32_t q = 0; q < 2u * ACT_SLOTS && q < n_kb; ++q) {
        if (produces(q)) send_kb_to_hub(c, src_for(q), act_base, q, kb_w, k_col);
    }

    for (uint32_t q = 0; q < n_kb; ++q) {
        if (is_cons) {
            wait_cb_acked_delta(CB_ACT, ack0, (uint16_t)((q + 1) * kb_w * MT));
            if (q + ACT_SLOTS < n_kb) {
                const uint32_t dsem = done_sem(q % ACT_SLOTS);
                if (q & 1u) {
                    inc_w(c.hubx, c.huby, dsem);
                } else {
                    inc_w(h1x, h1y, dsem);
                }
            }
        }
        const uint32_t q_send = q + 2u * ACT_SLOTS;
        if (q_send < n_kb && produces(q_send)) {
            const uint32_t m_send = q_send >> 1;
            if (q_send & 1u) {
                wait_ge(S_H1_FREE, h1_base + m_send - (ACT_SLOTS - 1u));
            } else {
                wait_ge(S_H0_FREE, h0_base + m_send - (ACT_SLOTS - 1u));
            }
            send_kb_to_hub(c, src_for(q_send), act_base, q_send, kb_w, k_col);
        }
    }
    if (n_even > ACT_SLOTS) st.h0_free += (n_even - ACT_SLOTS);
    if (n_odd > ACT_SLOTS) st.h1_free += (n_odd - ACT_SLOTS);
}

LVA_NOINL void ship_stat_owner(const Core& c, uint32_t o32_addr, uint32_t A) {
    const uint32_t n = c.lin;
    const uint32_t red = RED_BASE + (n / OWN_PER_RED);
    const uint32_t slot = n % OWN_PER_RED;
    cb_point(CB_O32, o32_addr, MT, T32);
    cb_wait_front(CB_O32, MT);
    const uint32_t l32 = get_read_ptr(CB_O32);
    const uint32_t rx = c.nocx_of(red), ry = c.nocy_of(red);
    const uint32_t dst_tile = A + RED_STAT_OFF + slot * T32;
    for (uint32_t r = 0; r < MT; ++r) {
        noc_async_write(l32 + r * T32, get_noc_addr(rx, ry, dst_tile + r * 128u), 128u);
        noc_async_write(l32 + r * T32 + 1024u, get_noc_addr(rx, ry, dst_tile + 1024u + r * 128u), 128u);
    }
    noc_async_write_barrier();
    inc_w(rx, ry, S_STAT);
    cb_pop_front(CB_O32, MT);
}

LVA_NOINL void ship_stat_reducer(const Core& c, uint32_t A) {
    const uint32_t rid = c.lin - RED_BASE;
    cb_point(CB_O32, A + RED_O32_OFF, 1, T32);
    cb_wait_front(CB_O32, 1);
    const uint32_t l32 = get_read_ptr(CB_O32);
    const uint32_t dst_tile = A + HUB_STAT_OFF + rid * T32;
    if constexpr (MT == 8) {
        noc_async_write(l32, get_noc_addr(c.hubx, c.huby, dst_tile), 2048u);
    } else {
        const uint32_t fb = MT * 128u;
        noc_async_write(l32, get_noc_addr(c.hubx, c.huby, dst_tile), fb);
        noc_async_write(l32 + 1024u, get_noc_addr(c.hubx, c.huby, dst_tile + 1024u), fb);
    }
    noc_async_write_barrier();
    inc_w(c.hubx, c.huby, S_STAT);
    cb_pop_front(CB_O32, 1);
}

// Hub + Senders 1-packet (2048 B) RMS-stat cross-chip exchange (exact full-width RMSNorm(3072)!)
LVA_NOINL void hub_rms_stat_exchange_brisc(
    const Core& c, uint32_t A, uint32_t stat_seq, uint32_t stat_slot, lva_tp_fab::LvaArBriscState& ar_st) {
    const uint32_t my_peer_l1 = A + HUB_PEER_STAT_OFF + stat_slot * TP_SIZE * T32 + MY_COORD * T32;
    if (c.is_hub()) {
        cb_point(CB_O32, my_peer_l1, 1, T32);
        cb_wait_front(CB_O32, 1);
        const uint32_t s0x = c.nocx[SENDER_X[0]], s0y = c.nocy[SENDER_Y];
        noc_async_write(my_peer_l1, get_noc_addr(s0x, s0y, A + STAT_STAGE_OFF), STAT_PKT_BYTES);
        if constexpr (TP_SIZE == 4u) {
            const uint32_t s2x = c.nocx[SENDER_X[2]], s2y = c.nocy[SENDER_Y];
            noc_async_write(my_peer_l1, get_noc_addr(s2x, s2y, A + STAT_STAGE_OFF), STAT_PKT_BYTES);
        }
        noc_async_write_barrier();
        inc_w(s0x, s0y, S_STAT_AR);
        if constexpr (TP_SIZE == 4u) {
            inc_w(c.nocx[SENDER_X[2]], c.nocy[SENDER_Y], S_STAT_AR);
        }
        cb_pop_front(CB_O32, 1);
    } else if (c.is_sender() && (c.sender_k == 0u || (TP_SIZE == 4u && c.sender_k == 2u))) {
        wait_ge(S_STAT_AR, stat_seq);
        lva_tp_fab::lva_stat_brisc_exchange(
            ar_st, A + STAT_STAGE_OFF, c.hubx, c.huby, my_peer_l1, STAT_PKT_BYTES);
        inc_w(c.hubx, c.huby, S_STAT_AR_GO);
    }
}

LVA_OS void op_end(
    const Core& c, uint32_t k, uint32_t stat_src, uint32_t stat_dst, uint32_t stat_bytes) {
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    wait_ge(S_NCDONE, k + 1);
    inc_w(c.hubx, c.huby, S_ARR);
    if (c.is_hub()) {
        wait_ge(S_ARR, NCORES * (k + 1));
        if (stat_bytes) {
            noc_async_write_multicast(
                stat_src, mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, stat_dst), stat_bytes, NCORES - 1, true);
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
    wait_ge(S_CTRL_RDY, 1);

    lva_tp_fab::LvaArBriscState ar_st;
    if (c.is_sender()) {
        lva_tp_fab::lva_ar_brisc_open(
            ar_st, TP_SIZE, MY_COORD, c.sender_k, NCOL,
            rta(R_CNT_BASE), rta(R_PEER_X), rta(R_PEER_Y), R_FAB0);
    }

    volatile tt_l1_ptr uint32_t* ctrl = ctrl_ptr();
    const uint32_t num_steps = ctrl[CTRL_NUM_STEPS];
    const uint32_t do_pred_kv = KV_COMMIT ? 0u : ctrl[CTRL_DO_PRED_KV];
    const uint32_t total_passes = KV_COMMIT ? 1u : (num_steps + do_pred_kv);

    const uint32_t A = cbase(CB_ARENA);
    const uint32_t act_base = cbase(CB_ACT);
    const uint32_t xloc_base = cbase(CB_XLOC);
    const uint32_t ff_base = cbase(CB_FF);
    const uint32_t stat_mc_base = cbase(CB_STAT_MC);
    const uint32_t oy0 = (c.nocy[0] < c.nocy[GRID_Y - 2]) ? c.nocy[0] : c.nocy[GRID_Y - 2];
    const uint32_t oy1 = (c.nocy[0] < c.nocy[GRID_Y - 2]) ? c.nocy[GRID_Y - 2] : c.nocy[0];
    constexpr uint32_t OWNER_MCAST_N = (GRID_Y - 1) * NCOL;

    BState st;
    uint32_t k = 0;
#ifdef LVA_PROF
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(A + 200 * 1024);
    if (c.is_hub()) {
        for (uint32_t i = 0; i < 64; ++i) prof[i] = 0;
    }
#endif

    for (uint32_t pass = 0; pass < total_passes; ++pass) {
        const bool is_pred_pass = (!KV_COMMIT) && (pass == num_steps);
        const bool skip_out = (KV_COMMIT != 0) || is_pred_pass;
        const uint32_t n_ops = skip_out ? N_OPS_KVONLY : N_OPS_FULL;
        const uint32_t write_slot = is_pred_pass ? ctrl[CTRL_PRED_WRITE_SLOT] : ctrl[CTRL_WRITE_SLOT];
        const uint32_t active_kv = is_pred_pass ? ctrl[CTRL_PRED_ACTIVE_KV] : ctrl[CTRL_ACTIVE_KV];
        uint32_t kv_bits[5];
        const uint32_t kvb_off = is_pred_pass ? CTRL_PRED_KV_BITS0 : CTRL_KV_BITS0;
        for (uint32_t i = 0; i < 5; ++i) kv_bits[i] = ctrl[kvb_off + i];
        uint32_t n_valid_kv = 0;
        for (uint32_t kt = 0; kt < active_kv; ++kt) {
            if (kv_code(kv_bits, kt) != 0) ++n_valid_kv;
        }
        const uint32_t n_kv_chunks = (n_valid_kv + KV_CHUNK - 1u) / KV_CHUNK;
        const uint32_t n_active_splits = (n_kv_chunks < ACT_SPLITS) ? n_kv_chunks : ACT_SPLITS;

        for (uint32_t op = 0; op < n_ops; ++op, ++k) {
            Op o;
            Lay L;
            take_oplay(o, L, k);
            const bool is_ar_op = (o.kind == K_O1 || o.kind == K_O2 || o.kind == K_FF2);
            const bool is_rms_op = (o.kind == K_QKV1 || o.kind == K_Q2);
            if (is_ar_op) ++st.ar_seq;
            if (is_rms_op) ++st.stat_seq;
            const uint32_t ar_slot = st.ar_seq & 1u;
            const uint32_t stat_slot = st.stat_seq & 1u;
            uint32_t stat_src = 0, stat_bytes = 0, stat_pop_tiles = 0;
#ifdef LVA_PROF
            uint32_t t_op0 = 0;
            if (c.is_hub() && pass == 0 && o.layer == 1) t_op0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif

            switch (o.kind) {
                case K_IN:
                    if (c.is_owner()) {
                        ship_stat_owner(c, A + L.o32, A);
                    } else if (c.is_reducer()) {
                        ship_stat_reducer(c, A);
                    } else if (c.is_hub()) {
                        cb_point(CB_O32, A + HUB_O32_OFF, 2 * MT, T32);
                        cb_wait_front(CB_O32, 2 * MT);
                        stat_src = get_read_ptr(CB_O32);
                        stat_bytes = 2 * MT * T32;
                        stat_pop_tiles = 2 * MT;
                    }
                    break;

                case K_NORM:
                    if (c.is_owner()) {
                        cb_point(CB_XLOC, xloc_base, MT, T8);
                        cb_wait_front(CB_XLOC, MT);
                        cb_pop_front(CB_XLOC, MT);
                    }
                    break;

                case K_QKV1:
                    run_kb_brisc(c, act_base, xloc_base, ff_base, N_KB_D, K_BLOCK, D_T, 2u * D_TP, false, st);
                    if (c.lin < D_TP) {
                        ship_stat_owner(c, A + L.o32, A);
                    } else if (c.lin < 2u * D_TP) {
                        const uint32_t vn = c.lin - D_TP;
                        const uint32_t h = vn / HD_T, d = vn % HD_T;
                        cb_point(CB_O8, A + L.o8, MT, T8);
                        cb_wait_front(CB_O8, MT);
                        const uint32_t lv = get_read_ptr(CB_O8);
                        for (uint32_t cfg = 0; cfg < B_CFG; ++cfg) {
                            for (uint32_t rl = 0; rl < MT_S; ++rl) {
                                wrp(C_V_CACHE, T8, kv_page(o.layer, cfg, h, write_slot + rl, d),
                                    lv + (cfg * MT_S + rl) * T8);
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O8, MT);
                    } else if (c.is_red_tp()) {
                        ship_stat_reducer(c, A);
                    } else {
                        hub_rms_stat_exchange_brisc(c, A, st.stat_seq, stat_slot, ar_st);
                        if (c.is_hub()) {
                            cb_point(CB_O32, A + HUB_O32_OFF, 2 * MT, T32);
                            cb_wait_front(CB_O32, 2 * MT);
                            stat_src = get_read_ptr(CB_O32);
                            stat_bytes = 2 * MT * T32;
                            stat_pop_tiles = 2 * MT;
                        }
                    }
                    break;

                case K_QK_ROPE:
                    if (c.lin < D_TP) {
                        const uint32_t n = c.lin;
                        const uint32_t peer = n ^ 2u;
                        const uint32_t h = n / HD_T, d = n % HD_T;
                        cb_point(CB_O16, A + L.o16, 2 * MT, T16);
                        cb_point(CB_O8, A + L.o8, MT, T8);

                        cb_wait_front(CB_O16, 2 * MT);
                        const uint32_t l1 = get_read_ptr(CB_O16);
                        const uint32_t px = c.nocx_of(peer), py = c.nocy_of(peer);
                        noc_async_write(l1, get_noc_addr(px, py, A + L.peer), 2 * MT * T16);
                        noc_async_write_barrier();
                        inc_w(px, py, S_PEER);
                        cb_pop_front(CB_O16, 2 * MT);

                        cb_wait_front(CB_O16, MT);
                        const uint32_t lq = get_read_ptr(CB_O16);
                        for (uint32_t cfg = 0; cfg < B_CFG; ++cfg) {
                            for (uint32_t rl = 0; rl < MT_S; ++rl) {
                                const uint32_t r = cfg * MT_S + rl;
                                wrp(C_Q_BUF, T16, qbuf_page(cfg, h, rl, d), lq + r * T16);
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, MT);

                        cb_wait_front(CB_O8, MT);
                        const uint32_t lk = get_read_ptr(CB_O8);
                        for (uint32_t cfg = 0; cfg < B_CFG; ++cfg) {
                            for (uint32_t rl = 0; rl < MT_S; ++rl) {
                                const uint32_t r = cfg * MT_S + rl;
                                wrp(C_K_CACHE, T8, kv_page(o.layer, cfg, h, write_slot + rl, d), lk + r * T8);
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O8, MT);
                    }
                    break;

                case K_ATTN1:
                    if constexpr (ACTION_MODE == 0) {
                        const AttnHead a = make_attn_head(c.x, c.y);
                        if (a.active) {
                            const uint32_t cfg = a.id / N_HEADS_TP;
                            const uint32_t h = a.id % N_HEADS_TP;
                            const uint32_t r = cfg * MT_S + a.rl;
                            cb_point(CB_O8, A + L.o8, HD_T, T8);
                            cb_wait_front(CB_O8, HD_T);
                            const uint32_t lo = get_read_ptr(CB_O8);
                            for (uint32_t d = 0; d < HD_T; ++d) {
                                const uint32_t own = h * HD_T + d;
                                noc_async_write(
                                    lo + d * T8,
                                    get_noc_addr(c.nocx_of(own), c.nocy_of(own), xloc_base + r * T8),
                                    T8);
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O8, HD_T);
                        }
                    } else if (c.lin < ATTN1_CORES) {
                        const uint32_t s = c.lin / (B_CFG * N_HEADS_TP);
                        const uint32_t bh = c.lin % (B_CFG * N_HEADS_TP);
                        if (s == 0) {
                            const uint32_t cfg = bh / N_HEADS_TP;
                            const uint32_t h = bh % N_HEADS_TP;
                            cb_point(CB_O8, A + L.o8, HD_T, T8);
                            cb_wait_front(CB_O8, HD_T);
                            const uint32_t lo = get_read_ptr(CB_O8);
                            for (uint32_t d = 0; d < HD_T; ++d) {
                                const uint32_t own = h * HD_T + d;
                                noc_async_write(
                                    lo + d * T8,
                                    get_noc_addr(c.nocx_of(own), c.nocy_of(own), xloc_base + cfg * T8),
                                    T8);
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O8, HD_T);
                        } else if (s < n_active_splits) {
                            cb_point(CB_O32, A + L.o32, SPLIT_TILES, T32);
                            cb_wait_front(CB_O32, SPLIT_TILES);
                            const uint32_t ls = get_read_ptr(CB_O32);
                            const uint32_t lx = c.nocx_of(bh), ly = c.nocy_of(bh);
                            noc_async_write(
                                ls, get_noc_addr(lx, ly, A + L.s32 + (s - 1u) * SPLIT_TILES * T32),
                                SPLIT_TILES * T32);
                            noc_async_write_barrier();
                            inc_w(lx, ly, S_SPLIT_RDY);
                            cb_pop_front(CB_O32, SPLIT_TILES);
                        }
                    }
                    break;

                case K_ATTN2:
                    if constexpr (ACTION_MODE == 0) {
                        const AttnHead a = make_attn_head(c.x, c.y);
                        if (a.active) {
                            const uint32_t cfg = a.id / N_HEADS_TP;
                            const uint32_t h = a.id % N_HEADS_TP;
                            const uint32_t r = cfg * MT_S + a.rl;
                            cb_point(CB_O8, A + L.o8, HD_T, T8);
                            cb_wait_front(CB_O8, HD_T);
                            const uint32_t lo = get_read_ptr(CB_O8);
                            for (uint32_t d = 0; d < HD_T; ++d) {
                                const uint32_t own = h * HD_T + d;
                                noc_async_write(
                                    lo + d * T8,
                                    get_noc_addr(c.nocx_of(own), c.nocy_of(own), xloc_base + r * T8),
                                    T8);
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O8, HD_T);
                        }
                    } else if (c.lin < ATTN2_CORES) {
                        const uint32_t cfg = c.lin / N_HEADS_TP;
                        const uint32_t h = c.lin % N_HEADS_TP;
                        cb_point(CB_O8, A + L.o8, HD_T, T8);
                        cb_wait_front(CB_O8, HD_T);
                        const uint32_t lo = get_read_ptr(CB_O8);
                        for (uint32_t d = 0; d < HD_T; ++d) {
                            const uint32_t own = h * HD_T + d;
                            noc_async_write(
                                lo + d * T8,
                                get_noc_addr(c.nocx_of(own), c.nocy_of(own), xloc_base + cfg * T8),
                                T8);
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O8, HD_T);
                    }
                    break;

                case K_O1:
                case K_O2:
                case K_FF2: {
                    const uint32_t n_kb = (o.kind == K_FF2) ? N_KB_F_TP : N_KB_O;
                    const uint32_t kb_w = (o.kind == K_FF2) ? K_BLOCK : K_BLOCK_O;
                    const uint32_t n_prod = (o.kind == K_FF2) ? D_T : D_TP;
                    run_kb_brisc(c, act_base, xloc_base, ff_base, n_kb, kb_w, n_prod, D_T, (o.kind == K_FF2), st);
                    const uint32_t my_ar = A + AR_SANCTUARY_OFF + ar_slot * AR_SLOT_BYTES + MY_COORD * AR_PART_BYTES;

                    if (c.is_owner()) {
                        // Phase 1: Wait for local partial -> signal Row-9 Fabric Sender(s)!
                        constexpr uint32_t O_AR_CB = AR_BFP8 ? CB_O8 : (AR_FP32 ? CB_O32 : CB_O16);
                        cb_point(O_AR_CB, my_ar, MT, AR_TILE_BYTES);
                        cb_wait_front(O_AR_CB, MT);
                        cb_pop_front(O_AR_CB, MT);
                        if (c.lin < 48u) {
                            inc_w(c.nocx[SENDER_X[0]], c.nocy[SENDER_Y], S_AR_OWN_RDY);
                            if constexpr (TP_SIZE == 4u) inc_w(c.nocx[SENDER_X[2]], c.nocy[SENDER_Y], S_AR_OWN_RDY);
                        } else {
                            inc_w(c.nocx[SENDER_X[1]], c.nocy[SENDER_Y], S_AR_OWN_RDY);
                            if constexpr (TP_SIZE == 4u) inc_w(c.nocx[SENDER_X[3]], c.nocy[SENDER_Y], S_AR_OWN_RDY);
                        }
                        // Phase 2: Wait for TRISC post-AR LN stat -> ship to Reducer!
                        ship_stat_owner(c, A + L.o32, A);
                    } else if (c.is_sender()) {
                        lva_tp_fab::lva_ar_brisc_send_and_wait<NCOL, AR_PKTS_PER_OWN, AR_PKT_BYTES>(
                            ar_st, my_ar, A, c.nocx, c.nocy, s_ptr(S_AR_PROD), s_ptr(S_AR_CONS));
                        inc_w(c.hubx, c.huby, S_AR_DONE);
                    } else if (c.is_reducer()) {
                        ship_stat_reducer(c, A);
                    } else if (c.is_hub()) {
                        // Wait for all N_SENDERS to finish AllReduce -> broadcast S_AR_GO to rows y=0..8!
#ifdef LVA_PROF
                        uint32_t t_ar0 = 0;
                        if (pass == 0 && o.layer == 1) t_ar0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
                        wait_ge(S_AR_DONE, N_SENDERS * st.ar_seq);
#ifdef LVA_PROF
                        if (pass == 0 && o.layer == 1) {
                            const uint32_t slot_p = (o.kind == K_O1) ? 20u : ((o.kind == K_O2) ? 21u : 22u);
                            prof[slot_p] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - t_ar0;
                        }
#endif
                        *s_ptr(S_SRC_ARGO) = st.ar_seq;
                        noc_semaphore_set_multicast(
                            s_addr(S_SRC_ARGO), mcast_addr(c.gx0, oy0, c.gx1, oy1, s_addr(S_AR_GO)), OWNER_MCAST_N);
                        noc_async_writes_flushed();
                        // Then wait for Hub LN stat output -> broadcast in op_end!
                        cb_point(CB_O32, A + HUB_O32_OFF, 2 * MT, T32);
                        cb_wait_front(CB_O32, 2 * MT);
                        stat_src = get_read_ptr(CB_O32);
                        stat_bytes = 2 * MT * T32;
                        stat_pop_tiles = 2 * MT;
                    }
                    break;
                }

                case K_Q2:
                    run_kb_brisc(c, act_base, xloc_base, ff_base, N_KB_D, K_BLOCK, D_T, D_TP, false, st);
                    if (c.lin < D_TP) {
                        ship_stat_owner(c, A + L.o32, A);
                    } else if (c.is_red_tp()) {
                        ship_stat_reducer(c, A);
                    } else {
                        hub_rms_stat_exchange_brisc(c, A, st.stat_seq, stat_slot, ar_st);
                        if (c.is_hub()) {
                            cb_point(CB_O32, A + HUB_O32_OFF, MT, T32);
                            cb_wait_front(CB_O32, MT);
                            stat_src = get_read_ptr(CB_O32);
                            stat_bytes = MT * T32;
                            stat_pop_tiles = MT;
                        }
                    }
                    break;

                case K_Q2_NORM:
                    if (c.lin < D_TP) {
                        const uint32_t n = c.lin;
                        const uint32_t h = n / HD_T, d = n % HD_T;
                        cb_point(CB_O16, A + L.o16, MT, T16);
                        cb_wait_front(CB_O16, MT);
                        const uint32_t lo = get_read_ptr(CB_O16);
                        for (uint32_t cfg = 0; cfg < B_CFG; ++cfg) {
                            for (uint32_t rl = 0; rl < MT_S; ++rl) {
                                wrp(C_Q_BUF, T16, qbuf_page(cfg, h, rl, d), lo + (cfg * MT_S + rl) * T16);
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, MT);
                    }
                    break;

                case K_FF1:
                    run_kb_brisc(c, act_base, xloc_base, ff_base, N_KB_D, K_BLOCK, D_T, D_T, false, st);
                    if (c.is_owner()) {
                        const uint32_t nc = ff1_ncols_tp(c.lin);
                        cb_point(CB_FF, ff_base, MAX_FF_COLS * MT, T8);
                        cb_wait_front(CB_FF, nc * MT);
                        cb_pop_front(CB_FF, nc * MT);
                    }
                    break;

                case K_OUT:
                    run_kb_brisc(c, act_base, xloc_base, ff_base, N_KB_D, K_BLOCK, D_T, KIN_T, false, st);
                    if (c.lin < KIN_T) {
                        const uint32_t col = c.lin;
                        const bool is_last = (pass + 1 == num_steps);
                        cb_point(CB_O32, A + L.o32, MT_S, T32);
                        cb_wait_front(CB_O32, MT_S);
                        const uint32_t l32 = get_read_ptr(CB_O32);
                        for (uint32_t r = 0; r < MT_S; ++r) {
                            wrp(C_XT, T32, r * KIN_T + col, l32 + r * T32);
                            if (is_last) wrp(C_OUT, T32, r * KIN_T + col, l32 + r * T32);
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O32, MT_S);
                    }
                    break;
                default: break;
            }
            op_end(c, k, stat_src, stat_mc_base, stat_bytes);
            if (stat_pop_tiles) cb_pop_front(CB_O32, stat_pop_tiles);
#ifdef LVA_PROF
            if (c.is_hub() && pass == 0 && o.layer == 1 && op >= OP_L0 && op < OP_L0 + 2 * OPS_PER_LAYER) {
                const uint32_t sub = (op - OP_L0) % OPS_PER_LAYER;
                prof[sub] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - t_op0;
            }
#endif
        }
    }
#ifdef LVA_PROF
    if (c.is_hub()) {
        asm volatile("fence" ::: "memory");
        wrp(C_KV_MASK, T16, 0, A + 200 * 1024);
        noc_async_write_barrier();
    }
#endif
    if (c.is_sender()) {
        lva_tp_fab::lva_ar_brisc_close(ar_st);
    }
    noc_async_full_barrier();
}
