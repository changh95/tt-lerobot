// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (EO1_PREFIX) NCRISC (NoC 0):
//   - Row 9 (WF_Y = 9): 50/50 exact-half bank-local depth-8 trid DRAM weight reader with background prefetch!
//   - Compute rows (y < NB): boot-load CB_CONST, CB_ROPE, CB_GAM; lock-free weight credits;
//     Dual-NoC West (x < 5, NoC-0) for Fused RMSNorm, CTX_V load, AND 1-pass L1 H multicast!
//   - Dual-NoC 50/50 Causal Attention: slot==0 in each 4-row KV strip reads & 2D-mcasts bf16 K_ALL on NoC-0
//     in parallel with BRISC reading & 2D-mcasting bf16 V_ALL on NoC-1!
#include "api/dataflow/dataflow_api.h"
#include "ep_defs.hpp"

using namespace eo1;
using namespace ep;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t NB = get_compile_time_arg_val(CT_NB);
constexpr uint32_t RPB = get_compile_time_arg_val(CT_RPB);
constexpr uint32_t OFF_O = get_compile_time_arg_val(CT_OFF_O);
constexpr uint32_t OFF_GU = get_compile_time_arg_val(CT_OFF_GU);
constexpr uint32_t OFF_DOWN = get_compile_time_arg_val(CT_OFF_DOWN);
constexpr auto acc_tile = TensorAccessorArgs<CT_ACC_TILE>();
constexpr auto acc_rm = TensorAccessorArgs<acc_tile.next_compile_time_args_offset()>();

FORCE_INLINE auto dram_t(uint32_t arg, uint32_t page) { return TensorAccessor(acc_tile, cra(arg), page); }
FORCE_INLINE auto dram_r(uint32_t arg, uint32_t page) { return TensorAccessor(acc_rm, cra(arg), page); }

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
    uint32_t x, y, lin, wfx, wfy, rowx0, rowx1;
    uint32_t kvx0, kvy0, kvx1, kvy1;
    uint32_t nocy[GRID_Y];
};

EO_OS void load_core(Core& c) {
    c.x = rta(R_X); c.y = rta(R_Y); c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX); c.wfy = rta(R_WFY);
    c.rowx0 = rta(R_ROWX0); c.rowx1 = rta(R_ROWX1);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
    c.kvx0 = rta(R_KV_X0); c.kvy0 = rta(R_KV_Y0);
    c.kvx1 = rta(R_KV_X1); c.kvy1 = rta(R_KV_Y1);
}

FORCE_INLINE void sync_op(uint32_t& gop) {
    ++gop;
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    *s_ptr(S_NCDONE) = gop;
    asm volatile("fence" ::: "memory");
    wait_ge(S_GO, gop);
}

EO_HOT void fused_rms_ncrisc(const Core& c, bool out_bfp8, uint32_t A, uint32_t gop, uint32_t& rtok0) {
    const uint32_t ry = c.nocy[c.y];
    const uint32_t fl = (gop << 16) + 1;

    if (c.x < 5) {
        wait_ge(S_RMS_S, fl);
        const uint32_t stat_src = A + L1_RMS_STAT;
        const uint32_t stat_dst = A + L1_RMS_R + c.x * RPB * T32;
        if (c.x > 0) wait_ge(S_RTOK0, ++rtok0);
        noc_async_write_multicast_loopback_src(stat_src, mcast_addr(c.rowx0, ry, c.rowx1, ry, stat_dst), RPB * T32, NCOL, false);
        noc_async_write_barrier();
        if (c.x + 1 < 5) {
            inc_w(cra(C_NOCX0 + c.x + 1), ry, S_RTOK0);
        } else {
            *s_ptr(S_SRC_RX0) = fl;
            noc_semaphore_set_multicast(s_addr(S_SRC_RX0), mcast_addr(c.rowx0, ry, c.rowx1, ry, s_addr(S_RX0)), NCOL - 1);
            noc_async_writes_flushed();
            *s_ptr(S_RX0) = fl;
            asm volatile("fence" ::: "memory");
        }
    }

    cb_point(CB_R, A + L1_RMS_R, RPB * NCOL, T32);
    cb_reserve_back(CB_R, RPB * NCOL);
    wait_ge(S_RX0, fl);
    wait_ge(S_RX0 + 1, fl);
    cb_push_back(CB_R, RPB * NCOL);

    if (c.x < 5) {
        const uint32_t c0 = split_we_0(L_DP, c.x) * 2;
        const uint32_t n_own = split_we_n(L_DP, c.x) * 2;
        const uint32_t tb = out_bfp8 ? T8 : T16;
        wait_ge(S_RMS_O, fl);
        const uint32_t osrc = A + L1_RMS_O16;
        const uint32_t idst = A + L1_IN0;
        if (c.x > 0) wait_ge(S_RTOK0, ++rtok0);
        for (uint32_t r = 0; r < RPB; ++r) {
            const uint32_t d_a = idst + (r * L_D + c0) * tb;
            noc_async_write_multicast_loopback_src(
                osrc + r * n_own * tb, mcast_addr(c.rowx0, ry, c.rowx1, ry, d_a), n_own * tb, NCOL, false);
        }
        noc_async_writes_flushed();
        if (c.x + 1 < 5) inc_w(cra(C_NOCX0 + c.x + 1), ry, S_RTOK0);
    }
}

EO_HOT void load_ctx_in0_west(const Core& c, uint32_t A, uint32_t& rtok0) {
    if (c.y >= NB || c.x >= 5) return;
    const uint32_t c0 = split_we_0(L_DP, c.x) * 2;
    const uint32_t cn = split_we_n(L_DP, c.x) * 2;
    const auto acc = dram_t(C_CTX_V, T16);
    const uint32_t dst = A + L1_IN0;
    const uint32_t r0 = c.y * RPB;
    for (uint32_t r = 0; r < RPB; ++r) {
        const uint32_t row = (r0 + r < PT) ? (r0 + r) : (PT - 1);
        for (uint32_t ci = 0; ci < cn; ++ci) {
            noc_async_read_page(row * L_D + c0 + ci, acc, dst + (r * L_D + c0 + ci) * T16);
        }
    }
    noc_async_read_barrier();
    const uint32_t ry = c.nocy[c.y];
    if (c.x > 0) wait_ge(S_RTOK0, ++rtok0);
    for (uint32_t r = 0; r < RPB; ++r) {
        const uint32_t a = dst + (r * L_D + c0) * T16;
        noc_async_write_multicast(a, mcast_addr(c.rowx0, ry, c.rowx1, ry, a), cn * T16, NCOL - 1, false);
    }
    noc_async_writes_flushed();
    if (c.x + 1 < 5) inc_w(cra(C_NOCX0 + c.x + 1), ry, S_RTOK0);
}

// Dual-NoC West (x < 5, NoC-0) L1 CB_HOWN -> bf16 L1_IN0 [RPB, h_cnt] (slice [h_lo, h_lo + h_cnt))
EO_HOT void load_l1_h_in0_west(const Core& c, uint32_t h_lo, uint32_t h_cnt, uint32_t A, uint32_t& rtok0) {
    if (c.y >= NB || c.x >= 5) return;
    const uint32_t k0 = 2 * split_we_0(L_GU_Q, c.x);
    const uint32_t pn = 2 * split_we_n(L_GU_Q, c.x);
    const uint32_t lo = (k0 > h_lo) ? k0 : h_lo;
    const uint32_t hi = (k0 + pn < h_lo + h_cnt) ? (k0 + pn) : (h_lo + h_cnt);
    const uint32_t src = cbase(CB_HOWN);
    const uint32_t dst = A + L1_IN0;
    const uint32_t ry = c.nocy[c.y];
    if (c.x > 0) wait_ge(S_RTOK0, ++rtok0);
    if (lo < hi) {
        const uint32_t cnt = hi - lo;
        for (uint32_t r = 0; r < RPB; ++r) {
            const uint32_t s_a = src + (r * pn + (lo - k0)) * T16;
            const uint32_t d_a = dst + (r * h_cnt + (lo - h_lo)) * T16;
            noc_async_write_multicast_loopback_src(s_a, mcast_addr(c.rowx0, ry, c.rowx1, ry, d_a), cnt * T16, NCOL, false);
        }
        noc_async_writes_flushed();
    }
    if (c.x + 1 < 5) inc_w(cra(C_NOCX0 + c.x + 1), ry, S_RTOK0);
}

// Dual-NoC 50/50 Causal Attention NCRISC: strip leader (slot == 0 in 4-row strip) reads & 2D-mcasts K_ALL on NoC-0!
EO_HOT void run_attn_ncrisc(const Core& c, uint32_t l, uint32_t A, uint32_t gop) {
    if (c.y >= 8) return;
    const uint32_t g = c.y >> 2;  // 0 (y=0..3) or 1 (y=4..7)
    const uint32_t slot = (c.y & 3u) * NCOL + c.x;
    if (slot != 0) return;

    const uint32_t kv_tiles = PT * L_HD;
    const uint32_t fl = (gop << 16) + 1;
    const auto kacc = dram_t(C_K_ALL, T16);
    const uint32_t kb = A + L1_ATT_K;
    for (uint32_t t = 0; t < PT; ++t) {
        for (uint32_t d = 0; d < L_HD; ++d) {
            noc_async_read_page(((l * L_HKV + g) * MAX_PT + t) * L_HD + d, kacc, kb + (d * PT + t) * T16);
        }
    }
    noc_async_read_barrier();
    const uint32_t ndst = 4 * NCOL - 1;
    noc_async_write_multicast(kb, mcast_addr(c.kvx0, c.kvy0, c.kvx1, c.kvy1, kb), kv_tiles * T16, ndst, false);
    noc_async_write_barrier();
    *s_ptr(S_SRC_KV0) = fl;
    noc_semaphore_set_multicast(s_addr(S_SRC_KV0), mcast_addr(c.kvx0, c.kvy0, c.kvx1, c.kvy1, s_addr(S_KV_RDY0)), ndst);
    noc_async_writes_flushed();
    *s_ptr(S_KV_RDY0) = fl;
    asm volatile("fence" ::: "memory");
}

EO_HOT uint32_t prefetch_w_issue(uint32_t which, uint32_t warena, uint32_t x, uint32_t A) {
    const MmSpec sp = mm_spec(which, x, OFF_O, OFF_GU, OFF_DOWN);
    const uint32_t pages = sp.np * sp.nq;
    const uint32_t n_pre = (pages < W_DEPTH) ? pages : W_DEPTH;
    if (n_pre == 0) return 0;
    const uint32_t pb = sp.pb;
    const bool is_west = (x < EAST_X);
    const uint32_t lx = is_west ? x : (x - EAST_X);
    constexpr uint32_t BANKS[8] = {
        get_compile_time_arg_val(CT_B0 + 0), get_compile_time_arg_val(CT_B0 + 1),
        get_compile_time_arg_val(CT_B0 + 2), get_compile_time_arg_val(CT_B0 + 3),
        get_compile_time_arg_val(CT_B4 + 0), get_compile_time_arg_val(CT_B4 + 1),
        get_compile_time_arg_val(CT_B4 + 2), get_compile_time_arg_val(CT_B4 + 3),
    };
    const uint32_t b_base = is_west ? 0u : 4u;
    for (uint32_t i = 0; i < n_pre; ++i) {
        const uint32_t idx = (sp.k_qt == sp.nq) ? i : ((i / sp.nq) * sp.k_qt + sp.k_q0 + (i % sp.nq));
        const uint32_t bank = BANKS[b_base + ((lx + idx) & 3u)];
        const uint32_t slot = sp.slot0 + (idx >> 2);
        noc_async_read_set_trid(1 + (i & 7u));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, warena + sp.arena_off + slot * pb),
            A + (i & 7u) * FEED_SLOT_STRIDE, pb);
    }
    return n_pre;
}

EO_HOT void feed_w_read(uint32_t which, uint32_t warena, uint32_t x, uint32_t A, uint32_t& wf_base, uint32_t pre_issued) {
    const MmSpec sp = mm_spec(which, x, OFF_O, OFF_GU, OFF_DOWN);
    const uint32_t pages = sp.np * sp.nq;
    if (pages == 0) return;
    const uint32_t pb = sp.pb;
    const bool is_west = (x < EAST_X);
    const uint32_t lx = is_west ? x : (x - EAST_X);
    constexpr uint32_t BANKS[8] = {
        get_compile_time_arg_val(CT_B0 + 0), get_compile_time_arg_val(CT_B0 + 1),
        get_compile_time_arg_val(CT_B0 + 2), get_compile_time_arg_val(CT_B0 + 3),
        get_compile_time_arg_val(CT_B4 + 0), get_compile_time_arg_val(CT_B4 + 1),
        get_compile_time_arg_val(CT_B4 + 2), get_compile_time_arg_val(CT_B4 + 3),
    };
    const uint32_t b_base = is_west ? 0u : 4u;

    uint32_t issued = pre_issued, completed = 0;
    while (completed < pages) {
        while (issued < pages && (issued - completed) < W_DEPTH &&
               (issued < W_DEPTH || s_read(S_WF_CONS) >= wf_base + issued + 1 - W_DEPTH)) {
            const uint32_t idx = (sp.k_qt == sp.nq) ? issued : ((issued / sp.nq) * sp.k_qt + sp.k_q0 + (issued % sp.nq));
            const uint32_t bank = BANKS[b_base + ((lx + idx) & 3u)];
            const uint32_t slot = sp.slot0 + (idx >> 2);
            noc_async_read_set_trid(1 + (issued & 7u));
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, warena + sp.arena_off + slot * pb),
                A + (issued & 7u) * FEED_SLOT_STRIDE, pb);
            ++issued;
        }
        if (completed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (completed & 7u))) {
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");
            *s_ptr(S_WF_PROD) = wf_base + completed + 1;
            ++completed;
        }
    }
    noc_async_read_set_trid(0);
    wf_base += pages;
}

EO_HOT void mm_receive(const Core& c, uint32_t which, uint32_t A, uint32_t gop) {
    const MmSpec sp = mm_spec(which, c.x, OFF_O, OFF_GU, OFF_DOWN);
    const uint32_t icb = sp.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t itb = sp.in0_8 ? T8 : T16;
    const uint32_t itiles = RPB * sp.kt;
    cb_point(icb, A + L1_IN0, itiles, itb);
    cb_push_back(icb, itiles);

    const uint32_t pt = sp.ct * sp.piece;
    const uint32_t wpages = sp.np * sp.nq;
    cb_point(CB_W8, A + sp.dst_off, sp.w_slots * pt, T8);

    const uint32_t fl = gop << 16;
    const uint32_t init_c = (sp.w_slots < wpages) ? sp.w_slots : wpages;
    if (init_c > 0) inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y, init_c);
    uint32_t wc = init_c, wp = 0;
    while (wp < wpages) {
        if (wc < wpages && cb_free(CB_W8) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(CB_W8, pt);
            ++wp;
        }
    }
    while (cb_free(icb) < itiles) {
    }
}

}  // namespace

void kernel_main() {
    Core c;
    load_core(c);
    const uint32_t A = cbase(CB_ARENA);

    cb_reserve_back(CB_CONST, 4);
    const auto cacc = dram_t(C_CONST, T16);
    for (uint32_t i = 0; i < 4; ++i) noc_async_read_page(i, cacc, get_write_ptr(CB_CONST) + i * T16);
    if (c.y < NB) {
        cb_point(CB_HOWN, cbase(CB_HOWN), RPB * 2 * split_we_n(L_GU_Q, c.x), T16);
        cb_reserve_back(CB_ROPE, RPB * 8);
        const auto racc = dram_t(C_ROPE, T16);
        const uint32_t rb = get_write_ptr(CB_ROPE);
        for (uint32_t r = 0; r < RPB; ++r) {
            const uint32_t row = (c.y * RPB + r < PT) ? (c.y * RPB + r) : (PT - 1);
            for (uint32_t j = 0; j < 8; ++j) noc_async_read_page(row * 8 + j, racc, rb + (r * 8 + j) * T16);
        }
        const uint32_t g0 = split_we_0(L_DP, c.x) * 2;
        const uint32_t gn = split_we_n(L_DP, c.x) * 2;
        const auto gacc = dram_r(C_GAM, 64);
        const uint32_t gb = cbase(CB_GAM);
        for (uint32_t ni = 0; ni < 2 * L_DEPTH - 1; ++ni) {
            for (uint32_t ci = 0; ci < gn; ++ci) {
                noc_async_read_page(ni * L_D + g0 + ci, gacc, gb + (ni * 8 + ci) * 64);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, 4);
    if (c.y < NB) cb_push_back(CB_ROPE, RPB * 8);

    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    uint32_t gop = 0, wf_base = 0, pre = 0, rtok0 = 0;

    // Step 0: Op EMBED + Fused Layer-0 input_layernorm -> bf16 L1_IN0
    if (c.y == WF_Y) {
        pre = prefetch_w_issue(MM_QKV, cra(C_WL0), c.x, A);
    } else if (c.y < NB) {
        fused_rms_ncrisc(c, false, A, gop, rtok0);
    }
    sync_op(gop);

    // 36 Decoder Layers (layers 0..34 full; layer 35 QKV -> K/V cache only!)
    for (uint32_t l = 0; l < L_DEPTH; ++l) {
        const uint32_t warena = cra(C_WL0 + l);
        const bool is_last = (l + 1 == L_DEPTH);

        // Op A: MM_QKV
        if (c.y == WF_Y) {
            feed_w_read(MM_QKV, warena, c.x, A, wf_base, pre);
            wait_ge(S_WF_CONS, wf_base);
            if (!is_last) pre = prefetch_w_issue(MM_O, warena, c.x, A);
        } else if (c.y < NB) {
            mm_receive(c, MM_QKV, A, gop);
        }
        sync_op(gop);

        if (is_last) break;

        // Op B: Dual-NoC 50/50 Causal W_ATTN
        run_attn_ncrisc(c, l, A, gop);
        sync_op(gop);

        // Op C0: Dual-NoC C_CTX_V -> bf16 L1_IN0
        load_ctx_in0_west(c, A, rtok0);
        sync_op(gop);

        // Op C1: MM_O + Dual-NoC Fused post_attention_layernorm -> bfp8 L1_IN0!
        if (c.y == WF_Y) {
            feed_w_read(MM_O, warena, c.x, A, wf_base, pre);
            wait_ge(S_WF_CONS, wf_base);
            pre = prefetch_w_issue(MM_GU, warena, c.x, A);
        } else if (c.y < NB) {
            mm_receive(c, MM_O, A, gop);
            fused_rms_ncrisc(c, false, A, gop, rtok0);
        }
        sync_op(gop);

        // Op D: MM_GU -> bf16 L1 CB_HOWN
        if (c.y == WF_Y) {
            feed_w_read(MM_GU, warena, c.x, A, wf_base, pre);
            wait_ge(S_WF_CONS, wf_base);
            pre = prefetch_w_issue((RPB == 1) ? MM_DOWN : MM_DOWN0, warena, c.x, A);
        } else if (c.y < NB) {
            mm_receive(c, MM_GU, A, gop);
        }
        sync_op(gop);

        if constexpr (RPB == 1) {
            // Op E0: 1-Pass Dual-NoC L1 CB_HOWN -> bf16 L1_IN0!
            load_l1_h_in0_west(c, 0, L_I, A, rtok0);
            sync_op(gop);

            // Op E1: 1-Pass MM_DOWN + Dual-NoC Fused input_layernorm(l+1) -> bf16 L1_IN0!
            if (c.y == WF_Y) {
                feed_w_read(MM_DOWN, warena, c.x, A, wf_base, pre);
                wait_ge(S_WF_CONS, wf_base);
                pre = prefetch_w_issue(MM_QKV, cra(C_WL0 + l + 1), c.x, A);
            } else if (c.y < NB) {
                mm_receive(c, MM_DOWN, A, gop);
                fused_rms_ncrisc(c, false, A, gop, rtok0);
            }
            sync_op(gop);
        } else {
            // RPB == 2: Zero-reread 2-half bf16 H (160 + 192 tiles) -> MM_DOWN0 + MM_DOWN1!
            load_l1_h_in0_west(c, 0, 160, A, rtok0);
            sync_op(gop);

            if (c.y == WF_Y) {
                feed_w_read(MM_DOWN0, warena, c.x, A, wf_base, pre);
                wait_ge(S_WF_CONS, wf_base);
                pre = prefetch_w_issue(MM_DOWN1, warena, c.x, A);
            } else if (c.y < NB) {
                mm_receive(c, MM_DOWN0, A, gop);
            }
            sync_op(gop);

            load_l1_h_in0_west(c, 160, 192, A, rtok0);
            sync_op(gop);

            if (c.y == WF_Y) {
                feed_w_read(MM_DOWN1, warena, c.x, A, wf_base, pre);
                wait_ge(S_WF_CONS, wf_base);
                pre = prefetch_w_issue(MM_QKV, cra(C_WL0 + l + 1), c.x, A);
            } else if (c.y < NB) {
                mm_receive(c, MM_DOWN1, A, gop);
                fused_rms_ncrisc(c, false, A, gop, rtok0);
            }
            sync_op(gop);
        }
    }
}
