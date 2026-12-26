// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (RDT2_VISION) v4 Turbo NCRISC (NoC 0):
//   - Row 9 (WF_Y = 9): 50/50 West/East bank-local depth-8 trid DRAM weight reader WITH background prefetch!
//   - Compute rows: boot-load permanent CB_CONST, CB_ROPE, CB_GAM, AND 64 KiB L1-cached CB_MSK (0 DRAM mask reads!);
//     lock-free weight credit & TRISC completion sync (cb_free(icb) == itiles -> ZERO races!);
//     Dual-NoC West (x < 5, NoC-0) for DRAM-in0, L1 H_own, AND Fused RMSNorm (CB_STAT & CB_O8)!
//     Dual-NoC 50/50 Attention (NoC-0 reads Q[0..3] + K in parallel with BRISC NoC-1 reading Q[4..7] + V)!
//   - 96-core direct 2x2 tile repack ([48, 40] -> [12, 160]) & final untilize ([12, 112] -> [384, 3584] RM)
#include "api/dataflow/dataflow_api.h"
#include "rv_defs.hpp"

using namespace rdt2;
using namespace rv;

namespace {

constexpr uint32_t OFF_O = get_compile_time_arg_val(CT_OFF_O);
constexpr uint32_t OFF_GU = get_compile_time_arg_val(CT_OFF_GU);
constexpr uint32_t OFF_DOWN = get_compile_time_arg_val(CT_OFF_DOWN);
constexpr uint32_t OFF_M2 = get_compile_time_arg_val(CT_OFF_M2);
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
    uint32_t x, y, lin, wfx, wfy, rowx0, rowx1, wk0, wk1;
    uint32_t nocy[GRID_Y];
    uint32_t qsp[ATT_QR];
};

R2_OS void load_core(Core& c) {
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX);
    c.wfy = rta(R_WFY);
    c.rowx0 = rta(R_ROWX0);
    c.rowx1 = rta(R_ROWX1);
    for (uint32_t i = 0; i < GRID_Y; ++i) {
        c.nocy[i] = rta(R_NOCY0 + i);
    }
    c.wk0 = rta(R_WK0);
    c.wk1 = rta(R_WK1);
    for (uint32_t i = 0; i < ATT_QR; ++i) {
        c.qsp[i] = rta(R_QSP0 + i);
    }
}

FORCE_INLINE void sync_op(uint32_t& gop) {
    ++gop;
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    *s_ptr(S_NCDONE) = gop;
    asm volatile("fence" ::: "memory");
    wait_ge(S_GO, gop);
}

// Dual-NoC Fused RMSNorm NCRISC handler:
//   - West (x < 5): multicasts CB_STAT -> L1_RMS_R on NoC-0 (parallel with BRISC East x >= 5 on NoC-1!)
//   - All cols: waits for all 11 S_RX0+u flags and pushes CB_R
//   - West (x < 5, !to_dram): multicasts CB_O8 -> L1_IN0 on NoC-0 (parallel with BRISC East x >= 5 on NoC-1!)
R2_HOT void fused_rms_ncrisc(const Core& c, bool to_dram, uint32_t A, uint32_t gop, uint32_t& rtok0) {
    const uint32_t ry = c.nocy[c.y];
    const uint32_t fl = (gop << 16) + 1;

    if (c.x < 5) {
        wait_ge(S_RMS_S, fl);
        const uint32_t stat_src = A + L1_RMS_STAT;
        const uint32_t stat_dst = A + L1_RMS_R + c.x * V_RPB * T32;
        if (c.x > 0) {
            wait_ge(S_RTOK0, ++rtok0);
        }
        noc_async_write_multicast_loopback_src(stat_src, mcast_addr(c.rowx0, ry, c.rowx1, ry, stat_dst), V_RPB * T32, NCOL, false);
        noc_async_write_barrier();
        if (c.x + 1 < 5) {
            inc_w(cra(C_NOCX0 + c.x + 1), ry, S_RTOK0);
        } else {
            // x == 4: ALL West stat[0..4] writes have strictly landed on ALL 11 cores -> 1 single flag!
            *s_ptr(S_SRC_RX0) = fl;
            noc_semaphore_set_multicast(s_addr(S_SRC_RX0), mcast_addr(c.rowx0, ry, c.rowx1, ry, s_addr(S_RX0)), NCOL - 1);
            noc_async_writes_flushed();
            *s_ptr(S_RX0) = fl;
            asm volatile("fence" ::: "memory");
        }
    }

    cb_point(CB_R, A + L1_RMS_R, V_RPB * NCOL, T32);
    cb_reserve_back(CB_R, V_RPB * NCOL);
    wait_ge(S_RX0, fl);
    wait_ge(S_RX0 + 1, fl);
    cb_push_back(CB_R, V_RPB * NCOL);

    if (!to_dram && c.x < 5) {
        const uint32_t c0 = split_we_0(V_D, c.x);
        const uint32_t n_own = split_we_n(V_D, c.x);
        wait_ge(S_RMS_O, fl);
        const uint32_t osrc = A + L1_RMS_O16;
        const uint32_t idst = A + L1_IN0;
        if (c.x > 0) {
            wait_ge(S_RTOK0, ++rtok0);
        }
        for (uint32_t r = 0; r < V_RPB; ++r) {
            const uint32_t d_a = idst + (r * V_D + c0) * T8;
            noc_async_write_multicast_loopback_src(
                osrc + r * n_own * T8, mcast_addr(c.rowx0, ry, c.rowx1, ry, d_a), n_own * T8, NCOL, false);
        }
        noc_async_writes_flushed();
        if (c.x + 1 < 5) {
            inc_w(cra(C_NOCX0 + c.x + 1), ry, S_RTOK0);
        }
    }
}

// Dual-NoC 50/50 Attention NCRISC helper: reads Q[0..3] + K on NoC-0 in parallel with BRISC reading Q[4..7] + V!
R2_HOT void run_attn_ncrisc(const Core& c, bool is_full, uint32_t A, uint32_t& att_go, uint32_t& att_k) {
    if (c.lin >= ATT_NCORES) {
        return;
    }
    const uint32_t h = c.lin / ATT_G;
    const uint32_t grp = c.lin % ATT_G;
    const uint32_t q0 = grp * ATT_QR;
    const auto qkv_acc = dram_t(C_QKV, T8);

    // Read first half of Q (rows 0..3 -> 12 tiles)
    const uint32_t qb = A + L1_ATT_Q8;
    for (uint32_t rq = 0; rq < 4; ++rq) {
        for (uint32_t d = 0; d < V_HD; ++d) {
            noc_async_read_page((h * V_M + q0 + rq) * V_HD + d, qkv_acc, qb + (rq * V_HD + d) * T8);
        }
    }

    if (!is_full) {
        // Window block: also read ALL union K tiles [wk0, wk1) in the exact same NoC-0 burst!
        const uint32_t nwk = c.wk1 - c.wk0;
        const uint32_t kvb = A + L1_ATT_KV8;
        for (uint32_t ki = 0; ki < nwk; ++ki) {
            const uint32_t kt = c.wk0 + ki;
            for (uint32_t d = 0; d < V_HD; ++d) {
                noc_async_read_page(((V_HEADS + h) * V_M + kt) * V_HD + d, qkv_acc, kvb + (d * nwk + ki) * T8);
            }
        }
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");
        *s_ptr(S_ATT_K) = ++att_k;
    } else {
        // Full block: finish Q[0..3], then read K_ch (24 tiles) for each of 6 double-buffered chunks!
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");
        *s_ptr(S_ATT_K) = ++att_k;
        for (uint32_t ch = 0; ch < FULL_CH; ++ch) {
            wait_ge(S_ATT_GO, ++att_go);
            const uint32_t kvb = s_read(S_ATT_PTR);
            const uint32_t kt0 = ch * FULL_KC;
            for (uint32_t ki = 0; ki < FULL_KC; ++ki) {
                const uint32_t kt = kt0 + ki;
                for (uint32_t d = 0; d < V_HD; ++d) {
                    noc_async_read_page(((V_HEADS + h) * V_M + kt) * V_HD + d, qkv_acc, kvb + (d * FULL_KC + ki) * T8);
                }
            }
            noc_async_read_barrier();
            asm volatile("fence" ::: "memory");
            *s_ptr(S_ATT_K) = ++att_k;
        }
    }
}

// Non-blocking background prefetch of up to W_DEPTH (8) weight pages on Row 9 across barriers/attn/mcasts!
R2_HOT uint32_t prefetch_w_issue(uint32_t which, uint32_t warena, uint32_t x, uint32_t A) {
    const MmSpec sp = mm_spec(which, x, OFF_O, OFF_GU, OFF_DOWN, OFF_M2);
    const uint32_t pages = sp.np * sp.sub * sp.nq;
    const uint32_t n_pre = (pages < W_DEPTH) ? pages : W_DEPTH;
    if (n_pre == 0) {
        return 0;
    }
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
        const uint32_t bank = BANKS[b_base + ((lx + i) & 3u)];
        const uint32_t slot = sp.slot0 + (i >> 2);
        noc_async_read_set_trid(1 + (i & 7u));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, warena + sp.arena_off + slot * pb),
            A + (i & 7u) * FEED_SLOT_STRIDE, pb);
    }
    return n_pre;
}

// 50/50 West/East Bank-Local depth-8 trid DRAM weight reader on Row 9 (accepts pre_issued!)
R2_HOT void feed_w_read(uint32_t which, uint32_t warena, uint32_t x, uint32_t A, uint32_t& wf_base, uint32_t pre_issued) {
    const MmSpec sp = mm_spec(which, x, OFF_O, OFF_GU, OFF_DOWN, OFF_M2);
    const uint32_t pages = sp.np * sp.sub * sp.nq;
    if (pages == 0) {
        return;
    }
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
            const uint32_t bank = BANKS[b_base + ((lx + issued) & 3u)];
            const uint32_t slot = sp.slot0 + (issued >> 2);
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

// Compute row lock-free weight credit & arrival handler + guaranteed TRISC completion before sync_op!
R2_HOT void mm_receive(const Core& c, uint32_t which, uint32_t A, uint32_t gop) {
    const MmSpec sp = mm_spec(which, c.x, OFF_O, OFF_GU, OFF_DOWN, OFF_M2);
    if (c.y >= sp.nb) {
        return;
    }
    const bool in0_8 = (which == MM_QKV || which == MM_O || which == MM_GU || which == MM_DOWN);
    const uint32_t icb = in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t itb = in0_8 ? T8 : T16;
    const uint32_t itiles = sp.rpb * sp.kt;
    cb_point(icb, A + L1_IN0, itiles, itb);
    cb_push_back(icb, itiles);

    const uint32_t wcb = sp.w_bf16 ? CB_W16 : CB_W8;
    const uint32_t wtb = sp.w_bf16 ? T16 : T8;
    const uint32_t pt = sp.ct * sp.piece;
    const uint32_t wpages = sp.np * sp.sub * sp.nq;
    cb_point(wcb, A + sp.dst_off, sp.w_slots * pt, wtb);

    const uint32_t fl = gop << 16;
    const uint32_t init_c = (sp.w_slots < wpages) ? sp.w_slots : wpages;
    if (init_c > 0) {
        inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y, init_c);
    }
    uint32_t wc = init_c, wp = 0;
    while (wp < wpages) {
        if (wc < wpages && cb_free(wcb) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(wcb, pt);
            ++wp;
        }
    }
    while (cb_free(icb) < itiles) {
    }
}

// Dual-NoC West (x < 5, NoC-0 left-to-right token chain) DRAM -> L1_IN0 loader
R2_HOT void load_dram_in0_west(
    const Core& c, uint32_t dram_arg, uint32_t nb, uint32_t rpb, uint32_t kt, uint32_t tb, uint32_t A, uint32_t& rtok0) {
    if (c.y >= nb || c.x >= 5) {
        return;
    }
    const uint32_t k0 = split_we_0(kt, c.x);
    const uint32_t kn = split_we_n(kt, c.x);
    const auto acc = dram_t(dram_arg, tb);
    const uint32_t dst = A + L1_IN0;
    const uint32_t r0 = c.y * rpb;
    if (kn > 0) {
        for (uint32_t r = 0; r < rpb; ++r) {
            for (uint32_t ki = 0; ki < kn; ++ki) {
                noc_async_read_page((r0 + r) * kt + k0 + ki, acc, dst + (r * kt + k0 + ki) * tb);
            }
        }
        noc_async_read_barrier();
    }
    const uint32_t ry = c.nocy[c.y];
    if (c.x > 0) {
        wait_ge(S_RTOK0, ++rtok0);
    }
    if (kn > 0) {
        for (uint32_t r = 0; r < rpb; ++r) {
            const uint32_t a = dst + (r * kt + k0) * tb;
            noc_async_write_multicast(a, mcast_addr(c.rowx0, ry, c.rowx1, ry, a), kn * tb, NCOL - 1, false);
        }
        noc_async_writes_flushed();
    }
    if (c.x + 1 < 5) {
        inc_w(cra(C_NOCX0 + c.x + 1), ry, S_RTOK0);
    }
}

// Dual-NoC West (x < 5, NoC-0 left-to-right) L1 CB_HOWN -> L1_IN0 row multicast
R2_HOT void load_l1_h_in0_west(const Core& c, uint32_t A, uint32_t& rtok0) {
    if (c.y >= V_NB || c.x >= 5) {
        return;
    }
    const uint32_t p0 = split_we_0(V_I, c.x);
    const uint32_t pn = split_we_n(V_I, c.x);
    const uint32_t src = cbase(CB_HOWN);
    const uint32_t dst = A + L1_IN0;
    const uint32_t ry = c.nocy[c.y];
    if (c.x > 0) {
        wait_ge(S_RTOK0, ++rtok0);
    }
    for (uint32_t r = 0; r < V_RPB; ++r) {
        const uint32_t s_a = src + r * pn * T8;
        const uint32_t d_a = dst + (r * V_I + p0) * T8;
        noc_async_write_multicast_loopback_src(s_a, mcast_addr(c.rowx0, ry, c.rowx1, ry, d_a), pn * T8, NCOL, false);
    }
    noc_async_writes_flushed();
    if (c.x + 1 < 5) {
        inc_w(cra(C_NOCX0 + c.x + 1), ry, S_RTOK0);
    }
}

// 96-core direct 2x2 Merger tile repack: C_LNQ_OUT [48, 40] -> C_MERG_IN [12, 160] bf16 TILE
R2_OS void run_merger_repack(const Core& c, uint32_t A) {
    if (c.lin >= 96) {
        return;
    }
    const uint32_t mr = c.lin / 8;
    const uint32_t grp = c.lin % 8;
    const uint32_t col0 = grp * 5;
    const uint32_t src_base = A;
    const uint32_t dst_base = A + 40960;
    const auto src_acc = dram_t(C_LNQ_OUT, T16);
    const auto dst_acc = dram_t(C_MERG_IN, T16);

    for (uint32_t r4 = 0; r4 < 4; ++r4) {
        for (uint32_t ci = 0; ci < 5; ++ci) {
            noc_async_read_page((4 * mr + r4) * V_D + (col0 + ci), src_acc, src_base + (r4 * 5 + ci) * T16);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t ci = 0; ci < 5; ++ci) {
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t dt = dst_base + (s * 5 + ci) * T16;
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t r4 = r >> 3;
                const uint32_t sr = ((r & 7u) << 2) + s;
                const uint32_t st = src_base + (r4 * 5 + ci) * T16;
                const uint32_t s_off = (sr >> 4) * 1024u + (sr & 15u) * 32u;
                const uint32_t d_off = (r >> 4) * 1024u + (r & 15u) * 32u;
                const uint32_t* s0 = reinterpret_cast<const uint32_t*>(st + s_off);
                const uint32_t* s1 = s0 + 128;
                uint32_t* d0 = reinterpret_cast<uint32_t*>(dt + d_off);
                uint32_t* d1 = d0 + 128;
                for (uint32_t w = 0; w < 8; ++w) {
                    d0[w] = s0[w];
                    d1[w] = s1[w];
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");

    for (uint32_t s = 0; s < 4; ++s) {
        for (uint32_t ci = 0; ci < 5; ++ci) {
            noc_async_write_page(mr * M_D + s * V_D + (col0 + ci), dst_acc, dst_base + (s * 5 + ci) * T16);
        }
    }
    noc_async_write_barrier();
}

// 96-core Untilize: C_M2_TILE [12, 112] bf16 TILE -> C_IMG_OUT [384, 3584] bf16 RM
R2_OS void run_untilize(const Core& c, uint32_t A) {
    if (c.lin >= 96) {
        return;
    }
    const uint32_t rt = c.lin / 8;
    const uint32_t grp = c.lin % 8;
    const uint32_t col0 = grp * 14;
    const uint32_t tile_base = A;
    const uint32_t rm_base = A + 32768;
    const auto src_acc = dram_t(C_M2_TILE, T16);
    for (uint32_t t = 0; t < 14; ++t) {
        noc_async_read_page(rt * M_OUT + col0 + t, src_acc, tile_base + t * T16);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    constexpr uint32_t ROW_BYTES = 14 * 64;
    for (uint32_t r = 0; r < 32; ++r) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(rm_base + r * ROW_BYTES);
        const uint32_t f_off = (r >> 4) * 1024u + (r & 15u) * 32u;
        for (uint32_t t = 0; t < 14; ++t) {
            const uint32_t* s0 = reinterpret_cast<const uint32_t*>(tile_base + t * T16 + f_off);
            const uint32_t* s1 = s0 + 128;
            uint32_t* d0 = dst + t * 16;
            uint32_t* d1 = d0 + 8;
            for (uint32_t w = 0; w < 8; ++w) {
                d0[w] = s0[w];
                d1[w] = s1[w];
            }
        }
    }
    asm volatile("fence" ::: "memory");

    const auto out_rm = dram_r(C_IMG_OUT, M_OUT * 64);
    for (uint32_t r = 0; r < 32; ++r) {
        noc_async_write(rm_base + r * ROW_BYTES, out_rm.get_noc_addr(rt * 32 + r, grp * ROW_BYTES), ROW_BYTES);
    }
    noc_async_write_barrier();
}

}  // namespace

void kernel_main() {
    Core c;
    load_core(c);
    const uint32_t A = cbase(CB_ARENA);

    // Boot-load static CB_CONST, CB_ROPE, CB_GAM, AND permanent 64 KiB L1 CB_MSK
    cb_reserve_back(CB_CONST, 5);
    const auto cacc = dram_t(C_CONST, T16);
    for (uint32_t i = 0; i < 5; ++i) {
        noc_async_read_page(i, cacc, get_write_ptr(CB_CONST) + i * T16);
    }
    if (c.y < V_NB) {
        cb_reserve_back(CB_ROPE, V_RPB * 5);
        const auto racc = dram_t(C_ROPE, T16);
        const uint32_t rb = get_write_ptr(CB_ROPE);
        for (uint32_t r = 0; r < V_RPB; ++r) {
            const uint32_t row = c.y * V_RPB + r;
            for (uint32_t j = 0; j < 5; ++j) {
                noc_async_read_page(row * 5 + j, racc, rb + (r * 5 + j) * T16);
            }
        }
        const uint32_t g0 = split_we_0(V_D, c.x);
        const uint32_t gn = split_we_n(V_D, c.x);
        const auto gacc = dram_r(C_GAM, 64);
        const uint32_t gb = cbase(CB_GAM);
        for (uint32_t ni = 0; ni < 2 * V_L + 1; ++ni) {
            for (uint32_t ci = 0; ci < gn; ++ci) {
                noc_async_read_page(ni * V_D + g0 + ci, gacc, gb + (ni * 4 + ci) * 64);
            }
        }
    }
    uint32_t total_m = 0;
    if (c.lin < ATT_NCORES) {
        for (uint32_t rq = 0; rq < ATT_QR; ++rq) {
            total_m += ((c.qsp[rq] >> 8) & 0xFFu) - (c.qsp[rq] & 0xFFu);
        }
        cb_reserve_back(CB_MSK, total_m);
        const uint32_t mb = get_write_ptr(CB_MSK);
        const auto macc = dram_t(C_MASK, T16);
        uint32_t mi = 0;
        for (uint32_t rq = 0; rq < ATT_QR; ++rq) {
            const uint32_t k0 = c.qsp[rq] & 0xFFu;
            const uint32_t k1 = (c.qsp[rq] >> 8) & 0xFFu;
            const uint32_t mb0 = (c.qsp[rq] >> 16) & 0xFFFFu;
            for (uint32_t j = 0; j < (k1 - k0); ++j) {
                noc_async_read_page(mb0 + j, macc, mb + (mi++) * T16);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, 5);
    if (c.y < V_NB) {
        cb_push_back(CB_ROPE, V_RPB * 5);
    }
    if (c.lin < ATT_NCORES) {
        cb_push_back(CB_MSK, total_m);
    }

    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    uint32_t gop = 0;
    uint32_t wf_base = 0;
    uint32_t pre = 0;
    uint32_t rtok0 = 0;
    uint32_t att_go = 0;
    uint32_t att_k = 0;

    // Step 0: Dual-NoC PIX load into L1_IN0
    if (c.y == WF_Y) {
        pre = prefetch_w_issue(MM_PATCH, cra(C_WPATCH), c.x, A);
    } else {
        load_dram_in0_west(c, C_PIX, V_NB, V_RPB, V_KP, T16, A, rtok0);
    }
    sync_op(gop);

    // Step 1: MM_PATCH + Dual-NoC Fused norm1(0) -> bfp8 L1_IN0
    if (c.y == WF_Y) {
        feed_w_read(MM_PATCH, cra(C_WPATCH), c.x, A, wf_base, pre);
        wait_ge(S_WF_CONS, wf_base);
        pre = prefetch_w_issue(MM_QKV, cra(C_WV0), c.x, A);
    } else if (c.y < V_NB) {
        mm_receive(c, MM_PATCH, A, gop);
        fused_rms_ncrisc(c, false, A, gop, rtok0);
    }
    sync_op(gop);

    // 32 ViT blocks
    for (uint32_t l = 0; l < V_L; ++l) {
        const uint32_t warena = cra(C_WV0 + l);

        // Op A: MM_QKV (pc=40, 43.5 KiB bursts) + Fused 2D RoPE
        if (c.y == WF_Y) {
            feed_w_read(MM_QKV, warena, c.x, A, wf_base, pre);
            wait_ge(S_WF_CONS, wf_base);
            pre = prefetch_w_issue(MM_O, warena, c.x, A);
        } else if (c.y < V_NB) {
            mm_receive(c, MM_QKV, A, gop);
        }
        sync_op(gop);

        // Op B: Dual-NoC 50/50 W_ATTN (NCRISC NoC-0 reads Q[0..3] + K || BRISC NoC-1 reads Q[4..7] + V!)
        run_attn_ncrisc(c, ((FULL_MASK >> l) & 1u) != 0, A, att_go, att_k);
        sync_op(gop);

        // Op C0: Dual-NoC C_CTX -> L1_IN0
        load_dram_in0_west(c, C_CTX, V_NB, V_RPB, V_DCTX, T8, A, rtok0);
        sync_op(gop);

        // Op C1: MM_O (pc=48, 52.2 KiB bursts) + Dual-NoC Fused norm2(l) -> bfp8 L1_IN0
        if (c.y == WF_Y) {
            feed_w_read(MM_O, warena, c.x, A, wf_base, pre);
            wait_ge(S_WF_CONS, wf_base);
            pre = prefetch_w_issue(MM_GU, warena, c.x, A);
        } else if (c.y < V_NB) {
            mm_receive(c, MM_O, A, gop);
            fused_rms_ncrisc(c, false, A, gop, rtok0);
        }
        sync_op(gop);

        // Op D: MM_GU (fast t_dim=1, ct=1, rp=6, pc=40!) -> L1 CB_HOWN
        if (c.y == WF_Y) {
            feed_w_read(MM_GU, warena, c.x, A, wf_base, pre);
            wait_ge(S_WF_CONS, wf_base);
            pre = prefetch_w_issue(MM_DOWN, warena, c.x, A);
        } else if (c.y < V_NB) {
            mm_receive(c, MM_GU, A, gop);
        }
        sync_op(gop);

        // Op E0: Dual-NoC L1 CB_HOWN -> L1_IN0
        load_l1_h_in0_west(c, A, rtok0);
        sync_op(gop);

        // Op E1: MM_DOWN (pc=55, nq=2) + Dual-NoC Fused norm1(l+1) / merger.ln_q
        if (c.y == WF_Y) {
            feed_w_read(MM_DOWN, warena, c.x, A, wf_base, pre);
            wait_ge(S_WF_CONS, wf_base);
            if (l + 1 < V_L) {
                pre = prefetch_w_issue(MM_QKV, cra(C_WV0 + l + 1), c.x, A);
            } else {
                pre = prefetch_w_issue(MM_M0, cra(C_WMERG), c.x, A);
            }
        } else if (c.y < V_NB) {
            mm_receive(c, MM_DOWN, A, gop);
            fused_rms_ncrisc(c, (l == V_L - 1), A, gop, rtok0);
        }
        sync_op(gop);
    }

    // Op F: 2x2 Merger tile repack [48, 40] -> [12, 160]
    run_merger_repack(c, A);
    sync_op(gop);

    // Op G0: Dual-NoC C_MERG_IN -> L1_IN0
    load_dram_in0_west(c, C_MERG_IN, M_NB, M_RPB, M_D, T16, A, rtok0);
    sync_op(gop);

    // Op G1: MM_M0 + erf GELU -> C_MERG_H
    if (c.y == WF_Y) {
        feed_w_read(MM_M0, cra(C_WMERG), c.x, A, wf_base, pre);
        wait_ge(S_WF_CONS, wf_base);
        pre = prefetch_w_issue(MM_M2, cra(C_WMERG), c.x, A);
    } else if (c.y < M_NB) {
        mm_receive(c, MM_M0, A, gop);
    }
    sync_op(gop);

    // Op H0: Dual-NoC C_MERG_H -> L1_IN0
    load_dram_in0_west(c, C_MERG_H, M_NB, M_RPB, M_D, T16, A, rtok0);
    sync_op(gop);

    // Op H1: MM_M2 -> C_M2_TILE
    if (c.y == WF_Y) {
        feed_w_read(MM_M2, cra(C_WMERG), c.x, A, wf_base, pre);
    } else if (c.y < M_NB) {
        mm_receive(c, MM_M2, A, gop);
    }
    sync_op(gop);

    // Op I: Untilize C_M2_TILE [12, 112] -> C_IMG_OUT [384, 3584] RM
    run_untilize(c, A);
    sync_op(gop);
}
