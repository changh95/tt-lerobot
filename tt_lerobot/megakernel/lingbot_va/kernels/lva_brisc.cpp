// SPDX-License-Identifier: Apache-2.0
//
// LingBot-VA 30-layer Wan2.2 DiT persistent megakernel — BRISC (NoC 1):
//   - Boot barrier + Hub K-block credit broker (double-buffered CB_ACT multicast!)
//   - 2-level tree reduction routing (96 owners -> 8 reducers 96..103 -> Hub 109 -> multicast CB_STAT_MC)
//   - Peer-to-peer RoPE half exchange (n <-> n^2) + head-first KV cache & Q scatter
//   - Direct L1 attention-output scatter into owner CB_XLOC (zero CTX DRAM roundtrip!)
#include "api/dataflow/dataflow_api.h"
#include "lva_defs.hpp"

using namespace lva;
using namespace lvd;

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
    uint32_t nocy[GRID_Y];
    bool is_hub() const { return lin == HUB_LIN; }
    bool is_owner() const { return lin < D_T; }
    bool is_reducer() const { return lin >= RED_BASE && lin < RED_BASE + N_REDUCERS; }
    uint32_t nocx_of(uint32_t l) const { return cra(C_NOCX0 + (l % NCOL)); }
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
    for (uint32_t i = 0; i < GRID_Y; ++i) {
        c.nocy[i] = rta(R_NOCY0 + i);
    }
}

constexpr uint32_t OP_WORDS = sizeof(Op) / 4;
constexpr uint32_t LAY_WORDS = sizeof(Lay) / 4;

FORCE_INLINE void take_oplay(Op& o, Lay& L, uint32_t k) {
    wait_ge(S_OPK, k + 1);
    volatile tt_l1_ptr uint32_t* d = share_ptr();
    uint32_t* s = reinterpret_cast<uint32_t*>(&o);
    for (uint32_t i = 0; i < OP_WORDS; ++i) {
        s[i] = d[i];
    }
    s = reinterpret_cast<uint32_t*>(&L);
    for (uint32_t i = 0; i < LAY_WORDS; ++i) {
        s[i] = d[OP_WORDS + i];
    }
}

LVA_OS void boot(const Core& c) {
    for (uint32_t w = 0; w < 16; ++w) {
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

struct BState {
    uint32_t prod0 = 0;
    uint32_t prod1 = 0;
    uint32_t ready_seq = 0;
    uint32_t done_cnt = 0;
    uint32_t free_seq = 0;
};

// Producer sends MT bf16 tiles from src_l1 into Hub CB_ACT[slot] at row-major offsets (r*16 + k_col)*T16
LVA_NOINL void send_kb_to_hub(const Core& c, uint32_t src_l1, uint32_t act_base, uint32_t slot, uint32_t k_col) {
    const uint32_t slot_base = act_base + slot * K_BLOCK * MT * T16;
    for (uint32_t r = 0; r < MT; ++r) {
        noc_async_write(src_l1 + r * T16, get_noc_addr(c.hubx, c.huby, slot_base + (r * K_BLOCK + k_col) * T16), T16);
    }
    noc_async_write_barrier();
    inc_w(c.hubx, c.huby, slot ? S_KB_PROD1 : S_KB_PROD0);
}

// Hub multicasts CB_ACT[slot] (K_BLOCK * MT bf16 tiles) + S_KB_READY
LVA_NOINL void hub_mcast_kb(const Core& c, uint32_t act_base, uint32_t slot, BState& st) {
    const uint32_t slot_addr = act_base + slot * K_BLOCK * MT * T16;
    const uint32_t bytes = K_BLOCK * MT * T16;
    if (slot == 0) {
        st.prod0 += K_BLOCK;
        wait_ge(S_KB_PROD0, st.prod0);
    } else {
        st.prod1 += K_BLOCK;
        wait_ge(S_KB_PROD1, st.prod1);
    }
    st.ready_seq += 1;
    noc_async_write_multicast(slot_addr, mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, slot_addr), bytes, NCORES - 1, true);
    noc_async_writes_flushed();
    *s_ptr(S_SRC_KBR) = st.ready_seq;
    noc_semaphore_set_multicast(
        s_addr(S_SRC_KBR), mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, s_addr(S_KB_READY)), NCORES - 1);
    noc_async_writes_flushed();
}

LVA_NOINL void hub_mcast_free(const Core& c, uint32_t n_consumers, BState& st) {
    st.done_cnt += n_consumers;
    wait_ge(S_KB_DONE, st.done_cnt);
    st.free_seq += 1;
    *s_ptr(S_SRC_KBF) = st.free_seq;
    noc_semaphore_set_multicast(
        s_addr(S_SRC_KBF), mcast_addr(c.gx0, c.gy0, c.gx1, c.gy1, s_addr(S_KB_FREE)), NCORES - 1);
    noc_async_writes_flushed();
}

// Unified double-buffered K-block multicast driver on BRISC (for all K-outer ops!)
//   from_ff=false: producer reads CB_XLOC (6 K-blocks, q = 0..5, group = c.lin / 16)
//   from_ff=true : producer reads CB_FF + (q/6)*MT*T16 (28 K-blocks, q = 0..27, group = c.lin / 16)
LVA_HOT void run_kb_brisc(
    const Core& c,
    uint32_t act_base,
    uint32_t xloc_base,
    uint32_t ff_base,
    uint32_t n_kb,
    uint32_t n_consumers,
    bool from_ff,
    BState& st) {
    if (c.is_hub()) {
        hub_mcast_kb(c, act_base, 0, st);
        if (n_kb > 1) {
            hub_mcast_kb(c, act_base, 1, st);
        }
        for (uint32_t q = 0; q < n_kb; ++q) {
            hub_mcast_free(c, n_consumers, st);
            if (q + 2 < n_kb) {
                hub_mcast_kb(c, act_base, (q + 2) & 1u, st);
            }
        }
        return;
    }

    const bool is_cons = (c.lin < n_consumers);
    const bool is_prod = c.is_owner();
    const uint32_t my_grp = c.lin / K_BLOCK;
    const uint32_t k_col = c.lin % K_BLOCK;
    auto src_for = [&](uint32_t q) -> uint32_t {
        return from_ff ? (ff_base + (q / N_KB_D) * MT * T16) : xloc_base;
    };
    auto produces = [&](uint32_t q) -> bool {
        if (!is_prod) return false;
        if ((q % N_KB_D) != my_grp) return false;
        return (!from_ff) || ((q / N_KB_D) < ff1_ncols(c.lin));
    };

    const uint16_t ack0 = is_cons ? cb_acked(CB_ACT) : 0;
    const uint32_t free_base = st.free_seq;

    // Pre-send q=0 (slot 0) and q=1 (slot 1) before waiting on consumer ack!
    if (produces(0)) {
        send_kb_to_hub(c, src_for(0), act_base, 0, k_col);
    }
    if (n_kb > 1 && produces(1)) {
        send_kb_to_hub(c, src_for(1), act_base, 1, k_col);
    }

    for (uint32_t q = 0; q < n_kb; ++q) {
        if (is_cons) {
            wait_cb_acked_delta(CB_ACT, ack0, (uint16_t)((q + 1) * K_BLOCK * MT));
            inc_w(c.hubx, c.huby, S_KB_DONE);
        }
        const uint32_t q_send = q + 2;
        if (q_send < n_kb && produces(q_send)) {
            wait_ge(S_KB_FREE, free_base + q + 1);
            send_kb_to_hub(c, src_for(q_send), act_base, q_send & 1u, k_col);
        }
    }
    st.free_seq += n_kb;
}

// Owner (0..95) ships MT fp32 stat tiles -> Reducer (96 + n/12) at A + RED_STAT_OFF + (n%12)*MT*T32
LVA_NOINL void ship_stat_owner(const Core& c, uint32_t o32_addr, uint32_t A) {
    const uint32_t n = c.lin;
    const uint32_t red = RED_BASE + (n / OWN_PER_RED);
    const uint32_t slot = n % OWN_PER_RED;
    cb_point(CB_O32, o32_addr, MT, T32);
    cb_wait_front(CB_O32, MT);
    const uint32_t l32 = get_read_ptr(CB_O32);
    const uint32_t rx = c.nocx_of(red), ry = c.nocy_of(red);
    noc_async_write(l32, get_noc_addr(rx, ry, A + RED_STAT_OFF + slot * MT * T32), MT * T32);
    noc_async_write_barrier();
    inc_w(rx, ry, S_STAT);
    cb_pop_front(CB_O32, MT);
}

// Reducer (96..103) ships MT fp32 summed stat tiles -> Hub at A + HUB_STAT_OFF + red_id*MT*T32
LVA_NOINL void ship_stat_reducer(const Core& c, uint32_t A) {
    const uint32_t rid = c.lin - RED_BASE;
    cb_point(CB_O32, A + RED_O32_OFF, MT, T32);
    cb_wait_front(CB_O32, MT);
    const uint32_t l32 = get_read_ptr(CB_O32);
    noc_async_write(l32, get_noc_addr(c.hubx, c.huby, A + HUB_STAT_OFF + rid * MT * T32), MT * T32);
    noc_async_write_barrier();
    inc_w(c.hubx, c.huby, S_STAT);
    cb_pop_front(CB_O32, MT);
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
    // Wait for NCRISC to finish reading CTRL_BUF into S_CTRL_OFF
    wait_ge(S_CTRL_RDY, 1);

    volatile tt_l1_ptr uint32_t* ctrl = ctrl_ptr();
    const uint32_t num_steps = ctrl[CTRL_NUM_STEPS];
    const uint32_t do_pred_kv = KV_COMMIT ? 0u : ctrl[CTRL_DO_PRED_KV];
    const uint32_t total_passes = KV_COMMIT ? 1u : (num_steps + do_pred_kv);

    const uint32_t A = cbase(CB_ARENA);
    const uint32_t act_base = cbase(CB_ACT);
    const uint32_t xloc_base = cbase(CB_XLOC);
    const uint32_t ff_base = cbase(CB_FF);
    const uint32_t stat_mc_base = cbase(CB_STAT_MC);
    BState st;
    uint32_t k = 0;

    for (uint32_t pass = 0; pass < total_passes; ++pass) {
        const bool is_pred_pass = (!KV_COMMIT) && (pass == num_steps);
        const bool skip_out = (KV_COMMIT != 0) || is_pred_pass;
        const uint32_t n_ops = skip_out ? N_OPS_KVONLY : N_OPS_FULL;
        const uint32_t write_slot = is_pred_pass ? ctrl[CTRL_PRED_WRITE_SLOT] : ctrl[CTRL_WRITE_SLOT];

        for (uint32_t op = 0; op < n_ops; ++op, ++k) {
            Op o;
            Lay L;
            take_oplay(o, L, k);
            uint32_t stat_src = 0, stat_bytes = 0, stat_pop_tiles = 0;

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
                        // Drain CB_XLOC FIFO count while keeping bytes intact at xloc_base!
                        cb_point(CB_XLOC, xloc_base, MT, T16);
                        cb_wait_front(CB_XLOC, MT);
                        cb_pop_front(CB_XLOC, MT);
                    }
                    break;

                case K_QKV1:
                    run_kb_brisc(c, act_base, xloc_base, ff_base, N_KB_D, D_T, false, st);
                    if (c.is_owner()) {
                        const uint32_t n = c.lin;
                        const uint32_t h = n / HD_T, d = n % HD_T;
                        // Write V directly to DRAM V_cache!
                        cb_point(CB_O16, A + L.o16, MT, T16);
                        cb_wait_front(CB_O16, MT);
                        const uint32_t lv = get_read_ptr(CB_O16);
                        for (uint32_t cfg = 0; cfg < B_CFG; ++cfg) {
                            for (uint32_t rl = 0; rl < MT_S; ++rl) {
                                wrp(C_V_CACHE, T16, kv_page(o.layer, cfg, h, write_slot + rl, d),
                                    lv + (cfg * MT_S + rl) * T16);
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, MT);
                        // Ship packed [sum(Q^2), sum(K^2)] to reducer!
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

                case K_QK_ROPE:
                    if (c.is_owner()) {
                        const uint32_t n = c.lin;
                        const uint32_t peer = n ^ 2u;
                        const uint32_t h = n / HD_T, d = n % HD_T;
                        cb_point(CB_O16, A + L.o16, 2 * MT, T16);
                        // Phase 1: send Q_norm, K_norm to peer core (n ^ 2)
                        cb_wait_front(CB_O16, 2 * MT);
                        const uint32_t l1 = get_read_ptr(CB_O16);
                        const uint32_t px = c.nocx_of(peer), py = c.nocy_of(peer);
                        noc_async_write(l1, get_noc_addr(px, py, A + L.peer), 2 * MT * T16);
                        noc_async_write_barrier();
                        inc_w(px, py, S_PEER);
                        cb_pop_front(CB_O16, 2 * MT);

                        // Phase 2: write rotated Q -> Q_BUF and rotated K -> K_cache
                        cb_wait_front(CB_O16, 2 * MT);
                        const uint32_t l2 = get_read_ptr(CB_O16);
                        for (uint32_t cfg = 0; cfg < B_CFG; ++cfg) {
                            for (uint32_t rl = 0; rl < MT_S; ++rl) {
                                const uint32_t r = cfg * MT_S + rl;
                                wrp(C_Q_BUF, T16, qbuf_page(cfg, h, rl, d), l2 + r * T16);
                                wrp(C_K_CACHE, T16, kv_page(o.layer, cfg, h, write_slot + rl, d), l2 + (MT + r) * T16);
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O16, 2 * MT);
                    }
                    break;

                case K_ATTN1:
                case K_ATTN2:
                    if (c.lin < ATTN_CORES) {
                        cb_point(CB_O16, A + L.o16, HD_T, T16);
                        for (uint32_t cl = 0; cl < ATTN_CFG_LOOP; ++cl) {
                            const uint32_t cfg = ACTION_MODE ? (c.lin / N_HEADS) : cl;
                            const uint32_t h = ACTION_MODE ? (c.lin % N_HEADS) : (c.lin / MT_S);
                            const uint32_t rl = ACTION_MODE ? 0u : (c.lin % MT_S);
                            const uint32_t r = cfg * MT_S + rl;
                            cb_wait_front(CB_O16, HD_T);
                            const uint32_t lo = get_read_ptr(CB_O16);
                            // Direct L1 scatter into owner cores 4*h + d at xloc_base + r * T16!
                            for (uint32_t d = 0; d < HD_T; ++d) {
                                const uint32_t own = h * HD_T + d;
                                noc_async_write(
                                    lo + d * T16,
                                    get_noc_addr(c.nocx_of(own), c.nocy_of(own), xloc_base + r * T16),
                                    T16);
                            }
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O16, HD_T);
                        }
                    }
                    break;

                case K_O1:
                case K_O2:
                case K_FF2:
                    run_kb_brisc(c, act_base, xloc_base, ff_base, (o.kind == K_FF2) ? N_KB_F : N_KB_D, D_T,
                                 (o.kind == K_FF2), st);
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

                case K_Q2:
                    run_kb_brisc(c, act_base, xloc_base, ff_base, N_KB_D, D_T, false, st);
                    if (c.is_owner()) {
                        ship_stat_owner(c, A + L.o32, A);
                    } else if (c.is_reducer()) {
                        ship_stat_reducer(c, A);
                    } else if (c.is_hub()) {
                        cb_point(CB_O32, A + HUB_O32_OFF, MT, T32);
                        cb_wait_front(CB_O32, MT);
                        stat_src = get_read_ptr(CB_O32);
                        stat_bytes = MT * T32;
                        stat_pop_tiles = MT;
                    }
                    break;

                case K_Q2_NORM:
                    if (c.is_owner()) {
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
                    run_kb_brisc(c, act_base, xloc_base, ff_base, N_KB_D, D_T, false, st);
                    if (c.is_owner()) {
                        const uint32_t nc = ff1_ncols(c.lin);
                        cb_point(CB_FF, ff_base, 5 * MT, T16);
                        cb_wait_front(CB_FF, nc * MT);
                        cb_pop_front(CB_FF, nc * MT);
                    }
                    break;

                case K_OUT:
                    run_kb_brisc(c, act_base, xloc_base, ff_base, N_KB_D, KIN_T, false, st);
                    if (c.lin < KIN_T) {
                        const uint32_t col = c.lin;
                        const bool is_last = (pass + 1 == num_steps);
                        cb_point(CB_O32, A + L.o32, MT_S, T32);
                        cb_wait_front(CB_O32, MT_S);
                        const uint32_t l32 = get_read_ptr(CB_O32);
                        for (uint32_t r = 0; r < MT_S; ++r) {
                            wrp(C_XT, T32, r * KIN_T + col, l32 + r * T32);
                            if (is_last) {
                                wrp(C_OUT, T32, r * KIN_T + col, l32 + r * T32);
                            }
                        }
                        noc_async_writes_flushed();
                        cb_pop_front(CB_O32, MT_S);
                    }
                    break;
                default: break;
            }
            op_end(c, k, stat_src, stat_mc_base, stat_bytes);
            if (stat_pop_tiles) {
                cb_pop_front(CB_O32, stat_pop_tiles);
            }
        }
    }
    noc_async_full_barrier();
}
