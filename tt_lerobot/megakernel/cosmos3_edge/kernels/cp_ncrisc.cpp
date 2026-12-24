// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3E_PREFIX) v2 NCRISC (NoC 0):
//   - Row 9 (WF_Y=9): 50/50 West/East bank-local depth-8 trid DRAM weight reader (~414 GB/s)!
//   - Rows 0..PT-1: boot-load static CBs, W_EMBED, lock-free weight credit & 11-way RMSNorm stat sync!
#include "api/dataflow/dataflow_api.h"
#include "cp_defs.hpp"

using namespace c3e;
using namespace cp;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t P_TOK = get_compile_time_arg_val(CT_P);
constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
C3_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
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
    uint32_t x, y, lin, wfx, wfy;
};

C3_OS void load_core(Core& c) {
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX);
    c.wfy = rta(R_WFY);
}

FORCE_INLINE void sync_op(uint32_t& gop) {
    ++gop;
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    *s_ptr(S_NCDONE) = gop;
    asm volatile("fence" ::: "memory");
    wait_ge(S_GO, gop);
}

FORCE_INLINE void wait_rms_stats(uint32_t r_addr, uint32_t gop) {
    cb_point(CB_R, r_addr, NCOL, T32);
    cb_reserve_back(CB_R, NCOL);
    const uint32_t fl = (gop << 16) + 1;
    for (uint32_t u = 0; u < NCOL; ++u) {
        wait_ge(S_RX0 + u, fl);
    }
    cb_push_back(CB_R, NCOL);
}

// Non-blocking background prefetch of up to W_DEPTH (8) weight pages on Row 9 across mbar/op_end/W_ATTN!
C3_HOT uint32_t prefetch_w_issue(uint32_t which, uint32_t l, uint32_t x, uint32_t A) {
    const MmSpec sp = mm_spec(which, x);
    const uint32_t pages = sp.np * sp.nq;
    const uint32_t n_pre = (pages < W_DEPTH) ? pages : W_DEPTH;
    if (n_pre == 0) return 0;
    const uint32_t pb = sp.ct * sp.piece * T8;
    const uint32_t warena = cra(C_WU0 + l);
    const bool is_west = (x < EAST_X);
    const uint32_t lx = is_west ? x : (x - EAST_X);
    const uint32_t local_p0 = is_west ? sp.p0 : (sp.p0 - west_groups(sp.ng));
    const uint32_t slot0 = local_p0 * (sp.nq >> 2);
    constexpr uint32_t BANKS[8] = {
        get_compile_time_arg_val(CT_B0 + 0), get_compile_time_arg_val(CT_B0 + 1),
        get_compile_time_arg_val(CT_B0 + 2), get_compile_time_arg_val(CT_B0 + 3),
        get_compile_time_arg_val(CT_B4 + 0), get_compile_time_arg_val(CT_B4 + 1),
        get_compile_time_arg_val(CT_B4 + 2), get_compile_time_arg_val(CT_B4 + 3),
    };
    const uint32_t b_base = is_west ? 0u : 4u;
    for (uint32_t i = 0; i < n_pre; ++i) {
        const uint32_t bank = BANKS[b_base + ((lx + i) & 3u)];
        const uint32_t slot = slot0 + (i >> 2);
#ifndef C3E_NO_DRAM
        noc_async_read_set_trid(1 + (i & 7u));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, warena + sp.arena_off + slot * pb),
            A + (i & 7u) * FEED_SLOT_STRIDE, pb);
#endif
    }
    return n_pre;
}

// Proportional West/East Bank-Local depth-8 trid DRAM weight reader on Row 9 (WF_Y = 9)
C3_HOT void feed_w_read(uint32_t which, uint32_t l, uint32_t x, uint32_t A, uint32_t& wf_base, uint32_t pre_issued) {
    const MmSpec sp = mm_spec(which, x);
    const uint32_t pages = sp.np * sp.nq;
    if (pages == 0) return;
    const uint32_t pb = sp.ct * sp.piece * T8;
    const uint32_t warena = cra(C_WU0 + l);
    const bool is_west = (x < EAST_X);
    const uint32_t lx = is_west ? x : (x - EAST_X);
    const uint32_t local_p0 = is_west ? sp.p0 : (sp.p0 - west_groups(sp.ng));
    const uint32_t slot0 = local_p0 * (sp.nq >> 2);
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
            const uint32_t slot = slot0 + (issued >> 2);
#ifndef C3E_NO_DRAM
            noc_async_read_set_trid(1 + (issued & 7u));
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, warena + sp.arena_off + slot * pb),
                A + (issued & 7u) * FEED_SLOT_STRIDE, pb);
#endif
            ++issued;
        }
#ifndef C3E_NO_DRAM
        if (completed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (completed & 7u))) {
#else
        if (completed < issued) {
#endif
            invalidate_l1_cache();
            asm volatile("fence" ::: "memory");
            *s_ptr(S_WF_PROD) = wf_base + completed + 1;
            ++completed;
        }
    }
    wf_base += pages;
}

// Compute row lock-free weight credit & arrival handler (ZERO blocking DRAM reads!)
C3_HOT void mm_receive(const Core& c, uint32_t which, uint32_t A, uint32_t gop) {
    const MmSpec sp = mm_spec(which, c.x);
    const uint32_t pt = sp.ct * sp.piece;
    const uint32_t wpages = sp.np * sp.nq;
    const bool is_down = (which == MM_DOWN);
    const uint32_t icb = is_down ? CB_IN08 : CB_IN0;
    const uint32_t iaddr = is_down ? (A + L1_HG) : (A + L1_IN0_D);
    const uint32_t itb = is_down ? T8 : T16;

    cb_point(icb, iaddr, sp.kt, itb);
    cb_push_back(icb, sp.kt);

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

    if (which == MM_O) {
        wait_rms_stats(A + OFF_WO_R, gop);
    } else if (which == MM_DOWN) {
        wait_rms_stats(A + OFF_WD_R, gop);
    }
}

C3_OS void run_embed_read(const Core& c, uint32_t A, uint32_t gop) {
    const uint32_t np = split_we_n(32, c.x);
    const uint32_t p0 = split_we_0(32, c.x);
    const uint32_t n_own = 2 * np;
    const uint32_t c0 = 2 * p0;
    const uint32_t row_bytes = n_own * 64;
    const uint32_t ids = A + OFF_EMB_TOK;
    const uint32_t rm = A + OFF_EMB_RM;

    rdp(C_TOK, P_TOK * 4, 0, ids);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const auto emb = dram(C_EMB, 2048 * 2);
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids);
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t pos = c.y * 32 + i;
        const uint32_t tk = (pos < P_TOK) ? tok[pos] : 0u;
        noc_async_read(emb.get_noc_addr(tk, c0 * 64), rm + i * row_bytes, row_bytes);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    cb_point(CB_S16, A + OFF_EMB_S16, n_own, T16);
    cb_reserve_back(CB_S16, n_own);
    const uint32_t dst = get_write_ptr(CB_S16);
    for (uint32_t r = 0; r < 32; ++r) {
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rm + r * row_bytes);
        for (uint32_t t = 0; t < n_own; ++t) {
            for (uint32_t h = 0; h < 2; ++h) {
                volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    dst + t * T16 + (((r >> 4) * 2 + h) * 256 + (r & 15) * 16) * 2);
                const uint32_t s0 = (t * 32 + h * 16) / 2;
                for (uint32_t w = 0; w < 8; ++w) {
                    d[w] = src[s0 + w];
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(CB_S16, n_own);
    wait_rms_stats(A + OFF_EMB_R, gop);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    const uint32_t A = cbase(CB_ARENA);

    if (c.y < PT) {
        // Boot-load permanent L1 constants, COS_P[y], SIN_P[y], KNORM, MASK_2D[y]
        cb_reserve_back(CB_CONST, CST_N);
        cb_reserve_back(CB_ROPE, 8);
        cb_reserve_back(CB_KNORM, 4);
        cb_reserve_back(CB_MASKL1, PT);
        const uint32_t a_cst = get_write_ptr(CB_CONST);
        const uint32_t a_rp  = get_write_ptr(CB_ROPE);
        const uint32_t a_kn  = get_write_ptr(CB_KNORM);
        const uint32_t a_mk  = get_write_ptr(CB_MASKL1);
        for (uint32_t i = 0; i < CST_N; ++i) rdp(C_CONST, T16, i, a_cst + i * T16);
        for (uint32_t d = 0; d < HD_T; ++d) {
            rdp(C_COS_P, T16, c.y * HD_T + d, a_rp + d * T16);
            rdp(C_SIN_P, T16, c.y * HD_T + d, a_rp + (HD_T + d) * T16);
            rdp(C_KNORM, T16, d, a_kn + d * T16);
        }
        for (uint32_t t = 0; t < PT; ++t) {
            rdp(C_MASK, T16, c.y * PT + t, a_mk + t * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_CONST, CST_N);
        cb_push_back(CB_ROPE, 8);
        cb_push_back(CB_KNORM, 4);
        cb_push_back(CB_MASKL1, PT);
    }

    uint32_t gop = 0;
    uint32_t wf_base = 0;
    uint32_t wf_pre = 0;

    // Op 0: W_EMBED + fused L0 RMSNorm (Row 9 prefetches Layer 0 W_QKV in background!)
    if (c.y < PT) run_embed_read(c, A, gop);
    else if (c.y == WF_Y) wf_pre = prefetch_w_issue(MM_QKV, 0, c.x, A);
    sync_op(gop);

    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        // 1. W_QKV
        if (c.y < PT) mm_receive(c, MM_QKV, A, gop);
        else if (c.y == WF_Y) {
            feed_w_read(MM_QKV, l, c.x, A, wf_base, wf_pre);
            wf_pre = 0;
            if (l + 1 < N_LAYERS) {
                wait_ge(S_WF_CONS, wf_base);
                wf_pre = prefetch_w_issue(MM_O, l, c.x, A);
            }
        }
        sync_op(gop);
        if (l + 1 == N_LAYERS) break;

        // 2. W_ATTN (x < H_KV, y < PT): Q & KV ALREADY in L1_Q / L1_KV; Row 9's W_O prefetch flies in background!
        if (c.y < PT && c.x < H_KV) {
            cb_point(CB_Q, A + L1_Q, GQA * HD_T, T16);
            cb_point(CB_KV8, A + L1_KV, 2 * PT * HD_T, T8);
            cb_push_back(CB_Q, GQA * HD_T);
            cb_push_back(CB_KV8, 2 * PT * HD_T);
        }
        sync_op(gop);

        // 3. W_O + fused RMS2
        if (c.y < PT) mm_receive(c, MM_O, A, gop);
        else if (c.y == WF_Y) {
            feed_w_read(MM_O, l, c.x, A, wf_base, wf_pre);
            wait_ge(S_WF_CONS, wf_base);
            wf_pre = prefetch_w_issue(MM_UP, l, c.x, A);
        }
        sync_op(gop);

        // 4. W_UP (CT=4, ReLU^2) -> L1_HG
        if (c.y < PT) mm_receive(c, MM_UP, A, gop);
        else if (c.y == WF_Y) {
            feed_w_read(MM_UP, l, c.x, A, wf_base, wf_pre);
            wait_ge(S_WF_CONS, wf_base);
            wf_pre = prefetch_w_issue(MM_DOWN, l, c.x, A);
        }
        sync_op(gop);

        // 5. W_DOWN + fused RMS1
        if (c.y < PT) mm_receive(c, MM_DOWN, A, gop);
        else if (c.y == WF_Y) {
            feed_w_read(MM_DOWN, l, c.x, A, wf_base, wf_pre);
            wait_ge(S_WF_CONS, wf_base);
            wf_pre = prefetch_w_issue(MM_QKV, l + 1, c.x, A);
        }
        sync_op(gop);
    }

    noc_async_read_set_trid(0);
    noc_async_full_barrier();
}
