// SPDX-License-Identifier: Apache-2.0
//
// LingBot-VA 30-layer Wan2.2 DiT persistent megakernel — NCRISC (NoC 0):
//   - Reads dynamic runtime CTRL_BUF (256 B) at boot (zero trace re-capture across chunks/steps!)
//   - Loads static CB_CONST (25 tiles)
//   - Streams direct 8-bank bfp8 weights (double-buffered K_BLOCK=16 tiles)
//   - Pushes K-block multicast tiles into CB_ACT as Hub signals S_KB_READY
//   - Streams double-buffered KV+Mask chunks (KV_CHUNK=8) for online self-attention
//   - Drives 2-level tree reduction arrivals on Reducers (96..103) and Hub (109)
#include "api/dataflow/dataflow_api.h"
#include "lva_defs.hpp"

using namespace lva;
using namespace lvd;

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
    uint32_t nocy[GRID_Y];
    bool is_hub() const { return lin == HUB_LIN; }
    bool is_owner() const { return lin < D_T; }
    bool is_reducer() const { return lin >= RED_BASE && lin < RED_BASE + N_REDUCERS; }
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

FORCE_INLINE void share_oplay(const Op& o, const Lay& L, uint32_t k) {
    volatile tt_l1_ptr uint32_t* d = share_ptr();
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

constexpr uint32_t K_DONE = 255;

LVA_OS void push_done() {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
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
    uint32_t delta_bits,
    uint32_t g_pos_bits,
    uint32_t g_neg_bits) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP, a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint32_t stat_off = RED_STAT_OFF;
    uint32_t o32_off = L.o32;

    switch (o.kind) {
        case K_IN:
            if (c.is_owner()) {
                kind = K_IN;
                a0 = (pass > 0) ? 1 : 0;  // pop previous pass CB_XRES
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
            if (c.is_owner()) {
                kind = K_QKV1;
            } else if (c.is_reducer()) {
                kind = K_REDUCE_L1;
                stat_off = RED_STAT_OFF;
                o32_off = RED_O32_OFF;
            } else if (c.is_hub()) {
                kind = K_HUB_STAT;
                a0 = STAT_RMS2;
                stat_off = HUB_STAT_OFF;
                o32_off = HUB_O32_OFF;
            }
            break;
        case K_QK_ROPE:
            if (c.is_owner()) {
                kind = K_QK_ROPE;
            }
            break;
        case K_ATTN1:
            if (c.lin < ATTN_CORES) {
                kind = K_ATTN1;
                a0 = active_kv;
            }
            break;
        case K_O1:
        case K_O2:
        case K_FF2:
            if (c.is_owner()) {
                kind = o.kind;
                a0 = is_first;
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
            if (c.is_owner()) {
                kind = K_Q2;
            } else if (c.is_reducer()) {
                kind = K_REDUCE_L1;
                stat_off = RED_STAT_OFF;
                o32_off = RED_O32_OFF;
            } else if (c.is_hub()) {
                kind = K_HUB_STAT;
                a0 = STAT_RMS1;
                stat_off = HUB_STAT_OFF;
                o32_off = HUB_O32_OFF;
            }
            break;
        case K_Q2_NORM:
            if (c.is_owner()) {
                kind = K_Q2_NORM;
            }
            break;
        case K_ATTN2:
            if (c.lin < ATTN_CORES) {
                kind = K_ATTN2;
            }
            break;
        case K_FF1:
            if (c.is_owner()) {
                kind = K_FF1;
                a0 = ff1_ncols(c.lin);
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
                                L.ss, L.m,    L.oacc, L.ocur, L.macc,   L.lacc, L.mcur, L.o16,  o32_off};
    for (uint32_t i = 0; i < OA_N; ++i) {
        d[OD_A + i] = A + off[i];
    }
    cb_push_back(CB_OPD, 1);
}

struct NState {
    uint32_t stat = 0;
    uint32_t peer = 0;
    uint32_t kb_ready = 0;
};

// Feed double-buffered CB_ACT (from Hub multicast) + double-buffered CB_W8 (from 8 DRAM banks)
// for a 1-col-per-owner K-outer matmul (K_O1, K_Q2, K_O2, K_FF2)
LVA_HOT void feed_kouter_1col(
    uint32_t act_base,
    uint32_t w_addr,
    uint32_t wl_arg,
    uint32_t reg_off,
    uint32_t n_kb,
    uint32_t n,
    NState& st) {
    cb_point(CB_ACT, act_base, 2 * K_BLOCK * MT, T16);
    cb_point(CB_W8, w_addr, 2 * K_BLOCK, T8);
    for (uint32_t q = 0; q < n_kb; ++q) {
        // Issue weight DRAM read for q while waiting on Hub K-block multicast for q!
        cb_reserve_back(CB_W8, K_BLOCK);
        rd_bank(wl_arg, reg_off, q * D_T + n, KB_ITEM_BYTES, get_write_ptr(CB_W8));
        st.kb_ready += 1;
        wait_ge(S_KB_READY, st.kb_ready);
        cb_reserve_back(CB_ACT, K_BLOCK * MT);
        cb_push_back(CB_ACT, K_BLOCK * MT);
        noc_async_read_barrier();
        cb_push_back(CB_W8, K_BLOCK);
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    // Wait for BRISC boot barrier (clears sync words & syncs all 110 cores)
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    // 1. Read dynamic CTRL_BUF (256 B) directly from DRAM bank 0 into CB_SYNC + S_CTRL_OFF
    noc_async_read(get_noc_addr_from_bank_id<true>(0, cra(C_CTRL)), cbase(CB_SYNC) + S_CTRL_OFF, CTRL_BYTES);
    // 2. Load static CB_CONST (25 bf16 tiles)
    cb_reserve_back(CB_CONST, CST_N);
    const uint32_t aconst = get_write_ptr(CB_CONST);
    for (uint32_t i = 0; i < CST_N; ++i) {
        rdp(C_CONST, T16, i, aconst + i * T16);
    }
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
    NState st;
    uint32_t k = 0;

    for (uint32_t pass = 0; pass < total_passes; ++pass) {
        const bool is_pred_pass = (!KV_COMMIT) && (pass == num_steps);
        const bool skip_out = (KV_COMMIT != 0) || is_pred_pass;
        const uint32_t n_ops = skip_out ? N_OPS_KVONLY : N_OPS_FULL;
        const uint32_t is_first = (is_pred_pass || KV_COMMIT) ? 0u : is_first_base;
        const uint32_t active_kv = is_pred_pass ? ctrl[CTRL_PRED_ACTIVE_KV] : ctrl[CTRL_ACTIVE_KV];
        const uint32_t delta_bits = skip_out ? 0u : ctrl[CTRL_DELTA0 + pass];

        for (uint32_t op = 0; op < n_ops; ++op, ++k) {
            const Op o = describe(op);
            const Lay L = layout(o);
            share_oplay(o, L, k);
            push_opd(o, L, c, A, pass, num_steps, is_first, active_kv, delta_bits, g_pos_bits, g_neg_bits);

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
                        for (uint32_t i = 0; i < MT_S * KIN_T; ++i) {
                            rdp(x_arg, T32, i, ax + i * T32);
                        }
                        rd_bank(C_WIN, 0, n, KIN_T * T16, get_write_ptr(CB_W16));
                        rdp(C_BIN, T16, n, get_write_ptr(CB_S16));
                        noc_async_read_barrier();
                        cb_push_back(CB_X32, MT_S * KIN_T);
                        cb_push_back(CB_W16, KIN_T);
                        cb_push_back(CB_S16, 1);
                    } else if (c.is_reducer()) {
                        cb_point(CB_STAT, A + RED_STAT_OFF, OWN_PER_RED * MT, T32);
                        cb_reserve_back(CB_STAT, OWN_PER_RED * MT);
                        st.stat += OWN_PER_RED;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, OWN_PER_RED * MT);
                    } else if (c.is_hub()) {
                        cb_point(CB_STAT, A + HUB_STAT_OFF, N_REDUCERS * MT, T32);
                        cb_reserve_back(CB_STAT, N_REDUCERS * MT);
                        st.stat += N_REDUCERS;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, N_REDUCERS * MT);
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
                    if (c.is_owner()) {
                        const uint32_t n = c.lin;
                        cb_point(CB_S16, A + L.s16, 3, T16);
                        cb_reserve_back(CB_S16, 3);
                        const uint32_t as = get_write_ptr(CB_S16);
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 0), as + 0 * T16);  // b_q1
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 1), as + 1 * T16);  // b_k1
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 2), as + 2 * T16);  // b_v1
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, 3);

                        cb_point(CB_ACT, act_base, 2 * K_BLOCK * MT, T16);
                        cb_point(CB_W8, A + L.w, 2 * K_BLOCK, T8);
                        for (uint32_t q = 0; q < N_KB_D; ++q) {
                            st.kb_ready += 1;
                            wait_ge(S_KB_READY, st.kb_ready);
                            cb_reserve_back(CB_ACT, K_BLOCK * MT);
                            cb_push_back(CB_ACT, K_BLOCK * MT);
                            for (uint32_t j = 0; j < 3; ++j) {
                                cb_reserve_back(CB_W8, K_BLOCK);
                                rd_bank(C_WL0 + o.layer, OFF_QKV1, (q * 3 + j) * D_T + n, KB_ITEM_BYTES,
                                        get_write_ptr(CB_W8));
                                noc_async_read_barrier();
                                cb_push_back(CB_W8, K_BLOCK);
                            }
                        }
                    } else if (c.is_reducer()) {
                        cb_point(CB_STAT, A + RED_STAT_OFF, OWN_PER_RED * MT, T32);
                        cb_reserve_back(CB_STAT, OWN_PER_RED * MT);
                        st.stat += OWN_PER_RED;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, OWN_PER_RED * MT);
                    } else if (c.is_hub()) {
                        cb_point(CB_STAT, A + HUB_STAT_OFF, N_REDUCERS * MT, T32);
                        cb_reserve_back(CB_STAT, N_REDUCERS * MT);
                        st.stat += N_REDUCERS;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, N_REDUCERS * MT);
                    }
                    break;

                case K_QK_ROPE:
                    if (c.is_owner()) {
                        const uint32_t n = c.lin;
                        const uint32_t d = n & 3u;
                        const uint32_t n16 = 2 + 2 * MT_S;
                        cb_point(CB_STAT_MC, stat_mc_base, 2 * MT, T32);
                        cb_reserve_back(CB_STAT_MC, 2 * MT);
                        cb_push_back(CB_STAT_MC, 2 * MT);
                        cb_point(CB_S16, A + L.s16, n16, T16);
                        cb_reserve_back(CB_S16, n16);
                        const uint32_t as = get_write_ptr(CB_S16);
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 3), as + 0 * T16);  // w_norm_q1_scaled
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 4), as + 1 * T16);  // w_norm_k1
                        for (uint32_t r = 0; r < MT_S; ++r) {
                            rdp(C_COS, T16, r * HD_T + d, as + (2 + r) * T16);
                            rdp(C_SIN, T16, r * HD_T + d, as + (2 + MT_S + r) * T16);
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, n16);

                        // Wait for peer core (n ^ 2) to write Q_norm, K_norm into A + L.peer
                        cb_point(CB_PEER, A + L.peer, 2 * MT, T16);
                        cb_reserve_back(CB_PEER, 2 * MT);
                        st.peer += 1;
                        wait_ge(S_PEER, st.peer);
                        cb_push_back(CB_PEER, 2 * MT);
                    }
                    break;

                case K_ATTN1:
                    if (c.lin < ATTN_CORES) {
                        cb_point(CB_Q, A + L.q, HD_T, T16);
                        cb_point(CB_KV, A + L.kv, 2 * KV_SLOT_T, T16);
                        for (uint32_t cl = 0; cl < ATTN_CFG_LOOP; ++cl) {
                            const uint32_t cfg = ACTION_MODE ? (c.lin / N_HEADS) : cl;
                            const uint32_t h = ACTION_MODE ? (c.lin % N_HEADS) : (c.lin / MT_S);
                            const uint32_t rl = ACTION_MODE ? 0u : (c.lin % MT_S);

                            cb_reserve_back(CB_Q, HD_T);
                            const uint32_t aq = get_write_ptr(CB_Q);
                            for (uint32_t d = 0; d < HD_T; ++d) {
                                rdp(C_Q_BUF, T16, qbuf_page(cfg, h, rl, d), aq + d * T16);
                            }
                            noc_async_read_barrier();
                            cb_push_back(CB_Q, HD_T);

                            for (uint32_t t0 = 0; t0 < active_kv; t0 += KV_CHUNK) {
                                const uint32_t n_cur = (active_kv - t0 < KV_CHUNK) ? (active_kv - t0) : KV_CHUNK;
                                cb_reserve_back(CB_KV, KV_SLOT_T);
                                const uint32_t akv = get_write_ptr(CB_KV);
                                for (uint32_t i = 0; i < n_cur; ++i) {
                                    const uint32_t kt = t0 + i;
                                    for (uint32_t d = 0; d < HD_T; ++d) {
                                        const uint32_t pg = kv_page(o.layer, cfg, h, kt, d);
                                        rdp(C_K_CACHE, T16, pg, akv + (i * HD_T + d) * T16);
                                        rdp(C_V_CACHE, T16, pg, akv + ((KV_CHUNK + i) * HD_T + d) * T16);
                                    }
                                    rdp(C_KV_MASK, T16, kt, akv + (2 * KV_CHUNK * HD_T + i) * T16);
                                }
                                noc_async_read_barrier();
                                cb_push_back(CB_KV, KV_SLOT_T);
                            }
                        }
                    }
                    break;

                case K_O1:
                case K_O2:
                case K_FF2:
                    if (c.is_owner()) {
                        const uint32_t n = c.lin;
                        const bool has_gate = (o.kind != K_O2);
                        const uint32_t n16 = has_gate ? 2u : 1u;
                        const uint32_t b_idx = (o.kind == K_O1) ? 5u : ((o.kind == K_O2) ? 8u : 9u);
                        const uint32_t reg_off = (o.kind == K_O1) ? OFF_O1 : ((o.kind == K_O2) ? OFF_O2 : OFF_FF2);
                        const uint32_t n_kb = (o.kind == K_FF2) ? N_KB_F : N_KB_D;

                        cb_point(CB_S16, A + L.s16, n16, T16);
                        cb_reserve_back(CB_S16, n16);
                        const uint32_t as = get_write_ptr(CB_S16);
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, b_idx), as);
                        if (has_gate) {
                            rdp(C_MOD_TAB, T16, mod_page(pass, o.layer, n), as + T16);
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, n16);

                        feed_kouter_1col(act_base, A + L.w, C_WL0 + o.layer, reg_off, n_kb, n, st);
                    } else if (c.is_reducer()) {
                        cb_point(CB_STAT, A + RED_STAT_OFF, OWN_PER_RED * MT, T32);
                        cb_reserve_back(CB_STAT, OWN_PER_RED * MT);
                        st.stat += OWN_PER_RED;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, OWN_PER_RED * MT);
                    } else if (c.is_hub()) {
                        cb_point(CB_STAT, A + HUB_STAT_OFF, N_REDUCERS * MT, T32);
                        cb_reserve_back(CB_STAT, N_REDUCERS * MT);
                        st.stat += N_REDUCERS;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, N_REDUCERS * MT);
                    }
                    break;

                case K_Q2:
                    if (c.is_owner()) {
                        const uint32_t n = c.lin;
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_reserve_back(CB_S16, 1);
                        rdp(C_LVEC, T16, lvec_page(o.layer, n, 6), get_write_ptr(CB_S16));  // b_q2_folded
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, 1);
                        feed_kouter_1col(act_base, A + L.w, C_WL0 + o.layer, OFF_Q2, N_KB_D, n, st);
                    } else if (c.is_reducer()) {
                        cb_point(CB_STAT, A + RED_STAT_OFF, OWN_PER_RED * MT, T32);
                        cb_reserve_back(CB_STAT, OWN_PER_RED * MT);
                        st.stat += OWN_PER_RED;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, OWN_PER_RED * MT);
                    } else if (c.is_hub()) {
                        cb_point(CB_STAT, A + HUB_STAT_OFF, N_REDUCERS * MT, T32);
                        cb_reserve_back(CB_STAT, N_REDUCERS * MT);
                        st.stat += N_REDUCERS;
                        wait_ge(S_STAT, st.stat);
                        cb_push_back(CB_STAT, N_REDUCERS * MT);
                    }
                    break;

                case K_Q2_NORM:
                    if (c.is_owner()) {
                        cb_point(CB_STAT_MC, stat_mc_base, 2 * MT, T32);
                        cb_reserve_back(CB_STAT_MC, MT);
                        cb_push_back(CB_STAT_MC, MT);
                        cb_point(CB_S16, A + L.s16, 1, T16);
                        cb_reserve_back(CB_S16, 1);
                        rdp(C_LVEC, T16, lvec_page(o.layer, c.lin, 7), get_write_ptr(CB_S16));  // w_norm_q2_scaled
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, 1);
                    }
                    break;

                case K_ATTN2:
                    if (c.lin < ATTN_CORES) {
                        cb_point(CB_Q, A + L.q, HD_T, T16);
                        cb_point(CB_KV, A + L.kv, TXT_SLOT_T, T16);
                        for (uint32_t cl = 0; cl < ATTN_CFG_LOOP; ++cl) {
                            const uint32_t cfg = ACTION_MODE ? (c.lin / N_HEADS) : cl;
                            const uint32_t h = ACTION_MODE ? (c.lin % N_HEADS) : (c.lin / MT_S);
                            const uint32_t rl = ACTION_MODE ? 0u : (c.lin % MT_S);

                            cb_reserve_back(CB_Q, HD_T);
                            cb_reserve_back(CB_KV, TXT_SLOT_T);
                            const uint32_t aq = get_write_ptr(CB_Q);
                            const uint32_t akv = get_write_ptr(CB_KV);
                            for (uint32_t d = 0; d < HD_T; ++d) {
                                rdp(C_Q_BUF, T16, qbuf_page(cfg, h, rl, d), aq + d * T16);
                            }
                            for (uint32_t kt = 0; kt < TXT_KV_TILES; ++kt) {
                                for (uint32_t d = 0; d < HD_T; ++d) {
                                    const uint32_t pg = txt_kv_page(o.layer, cfg, h, kt, d);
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
                    }
                    break;

                case K_FF1:
                    if (c.is_owner()) {
                        const uint32_t n = c.lin;
                        const uint32_t nc = ff1_ncols(n);
                        cb_point(CB_S16, A + L.s16, nc, T16);
                        cb_reserve_back(CB_S16, nc);
                        const uint32_t as = get_write_ptr(CB_S16);
                        for (uint32_t j = 0; j < nc; ++j) {
                            rdp(C_LVEC, T16, lvec_page(o.layer, n, 10 + j), as + j * T16);
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, nc);

                        cb_point(CB_ACT, act_base, 2 * K_BLOCK * MT, T16);
                        cb_point(CB_W8, A + L.w, 2 * K_BLOCK, T8);
                        for (uint32_t q = 0; q < N_KB_D; ++q) {
                            st.kb_ready += 1;
                            wait_ge(S_KB_READY, st.kb_ready);
                            cb_reserve_back(CB_ACT, K_BLOCK * MT);
                            cb_push_back(CB_ACT, K_BLOCK * MT);
                            for (uint32_t j = 0; j < nc; ++j) {
                                const uint32_t p = j * D_T + n;
                                cb_reserve_back(CB_W8, K_BLOCK);
                                rd_bank(C_WL0 + o.layer, OFF_FF1, q * F_T + p, KB_ITEM_BYTES, get_write_ptr(CB_W8));
                                noc_async_read_barrier();
                                cb_push_back(CB_W8, K_BLOCK);
                            }
                        }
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
                        if (ACTION_MODE) {
                            rdp(C_ACT_MASK, T16, 0, as + T16);
                        }
                        const uint32_t x_arg = (pass == 0) ? C_NOISE : C_XT;
                        const uint32_t ax = get_write_ptr(CB_S32);
                        for (uint32_t r = 0; r < MT_S; ++r) {
                            rdp(x_arg, T32, r * KIN_T + col, ax + r * T32);
                        }
                        noc_async_read_barrier();
                        cb_push_back(CB_S16, n16);
                        cb_push_back(CB_S32, MT_S);

                        cb_point(CB_ACT, act_base, 2 * K_BLOCK * MT, T16);
                        cb_point(CB_W16, A + L.w, 2 * K_BLOCK, T16);
                        for (uint32_t q = 0; q < N_KB_D; ++q) {
                            cb_reserve_back(CB_W16, K_BLOCK);
                            rd_bank(C_WOUT, 0, q * KIN_T + col, K_BLOCK * T16, get_write_ptr(CB_W16));
                            st.kb_ready += 1;
                            wait_ge(S_KB_READY, st.kb_ready);
                            cb_reserve_back(CB_ACT, K_BLOCK * MT);
                            cb_push_back(CB_ACT, K_BLOCK * MT);
                            noc_async_read_barrier();
                            cb_push_back(CB_W16, K_BLOCK);
                        }
                    } else {
                        st.kb_ready += N_KB_D;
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
