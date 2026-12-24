// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3E_GEN_DENOISE) v2 NCRISC (NoC 0):
//   - Boot-loads CB_CONST, CB_CTRL (runtime num_steps + UniPC/Euler coeffs), CB_ROPE, CB_GVEC (compact 8-tile 28L),
//     CB_MASK_G, AND sharded 28L bfp8 prefix KV cache into CB_KV_L1 (ZERO KV DRAM reads across all 30 steps!)
//   - Row 9 (WF_Y=9): 50/50 West/East bank-local depth-8 trid DRAM weight reader (~414 GB/s)!
//   - Rows 0..8: W_GEN_IN, lock-free weight credit & 11-way RMSNorm stat sync, L1-only KV mcast, W_GEN_OUT!
#include "api/dataflow/dataflow_api.h"
#include "cg_defs.hpp"

using namespace c3e;
using namespace cg;

namespace {

constexpr uint32_t PT = get_compile_time_arg_val(CT_PT);
constexpr uint32_t MAX_PT = get_compile_time_arg_val(CT_MAX_PT);
constexpr uint32_t NKT = PT + GT;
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
FORCE_INLINE void mcast_flag(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t ndst,
    uint32_t src_w, uint32_t flg_w, uint32_t val) {
    *s_ptr(src_w) = val;
    noc_semaphore_set_multicast(s_addr(src_w), mcast_addr(x0, y0, x1, y1, s_addr(flg_w)), ndst);
    noc_async_writes_flushed();
}

struct Core {
    uint32_t x, y, lin, wfx, wfy, colx, rowx0, rowx1, y_lo, y_hi, qkv_pack;
    uint32_t nocy[GRID_Y];
};

C3_OS void load_core(Core& c) {
    c.x = rta(R_X);
    c.y = rta(R_Y);
    c.lin = rta(R_LIN);
    c.wfx = rta(R_WFX);
    c.wfy = rta(R_WFY);
    c.colx = rta(R_COLX);
    c.rowx0 = rta(R_ROWX0);
    c.rowx1 = rta(R_ROWX1);
    c.qkv_pack = rta(R_QKV_PACK);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
    const uint32_t ny0 = c.nocy[0], ny1 = c.nocy[GT - 1];
    c.y_lo = (ny0 < ny1) ? ny0 : ny1;
    c.y_hi = (ny0 < ny1) ? ny1 : ny0;
}

struct NState {
    uint32_t ntok = 0;
    uint32_t nc_go = 0;
};

// Zero-collision left-to-right (NOC_0 flow) token-chained row multicast for West columns (0 .. n_west-1)!
FORCE_INLINE void row_mcast_noc0(
    const Core& c, uint32_t n_west, uint32_t src, uint32_t bytes, NState& ns) {
    const uint32_t ry = c.nocy[c.y];
    if (c.x > 0) {
        wait_ge(S_RTOK0, ++ns.ntok);
    }
    noc_async_write_multicast(src, mcast_addr(c.rowx0, ry, c.rowx1, ry, src), bytes, NCOL - 1, false);
    noc_async_writes_flushed();
    if (c.x + 1 < n_west) {
        inc_w(cra(C_NOCX0 + c.x + 1), ry, S_RTOK0);
    }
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

// Dual-NoC RMSNorm handler on compute rows (West cols send STAT + XN_G on NOC_0 in parallel with East on NOC_1!)
C3_HOT void fused_rms_ncrisc(const Core& c, uint32_t r_addr, uint32_t A, uint32_t gop, NState& ns) {
    if (c.x < EAST_X) {
        const uint32_t np = split_we_n(32, c.x);
        const uint32_t n_own = 2 * np;
        const uint32_t c0 = 2 * split_we_0(32, c.x);
        const uint32_t ry = c.nocy[c.y];
        const uint32_t stat_addr = r_addr + c.x * T32;
        const uint32_t fl = (gop << 16) + 1;

        const uint32_t g1 = ++ns.nc_go;
        wait_ge(S_NC_MCAST, g1);
        if (c.x > 0) {
            wait_ge(S_RTOK0, ++ns.ntok);
        }
        *s_ptr(S_RX0 + c.x) = fl;
        noc_async_write_multicast(stat_addr, mcast_addr(c.rowx0, ry, c.rowx1, ry, stat_addr), T32, NCOL - 1, true);
        mcast_flag(c.rowx0, ry, c.rowx1, ry, NCOL - 1, S_SRC_R0, S_RX0 + c.x, fl);
        if (c.x + 1 < EAST_X) {
            inc_w(cra(C_NOCX0 + c.x + 1), ry, S_RTOK0);
        }
        asm volatile("fence" ::: "memory");
        *s_ptr(S_NC_STAT) = g1;

        wait_rms_stats(r_addr, gop);

        const uint32_t g2 = ++ns.nc_go;
        wait_ge(S_NC_MCAST, g2);
        row_mcast_noc0(c, EAST_X, A + L1_IN0_D + c0 * T16, n_own * T16, ns);
    } else {
        wait_rms_stats(r_addr, gop);
    }
}

// Dual-NoC W_QKV unicast burst on NOC_0 for West columns (runs in parallel with East cols on NOC_1!)
C3_HOT void qkv_write_noc0(const Core& c, uint32_t A, NState& ns) {
    if (c.x >= EAST_X) return;
    wait_ge(S_NC_MCAST, ++ns.nc_go);
    const MmSpec sp = mm_spec(MM_QKV, c.x);
    const uint32_t ry = c.nocy[c.y];
    const uint32_t b16 = A + OFF_QKV_O16;
    const uint32_t b8 = A + OFF_QKV_O8;
    uint32_t o16_i = 0, o8_i = 0;
    for (uint32_t s = 0; s < sp.np; ++s) {
        const uint32_t code = (c.qkv_pack >> (6 * s)) & 63u;
        if (code < H_Q) {
            const uint32_t g = code >> 1;
            const uint32_t hh = code & 1u;
            const uint32_t gx = cra(C_NOCX0 + g);
            noc_async_write(b16 + o16_i * T16, get_noc_addr(gx, ry, A + L1_Q + hh * 4 * T16), 4 * T16);
            o16_i += 4;
        } else if (code < H_Q + H_KV) {
            const uint32_t g = code - H_Q;
            const uint32_t gx = cra(C_NOCX0 + g);
            const uint32_t l1 = b8 + o8_i * T8;
            for (uint32_t r = 0; r < GT; ++r) {
                const uint32_t dy = c.nocy[r];
                for (uint32_t d = 0; d < HD_T; ++d) {
                    noc_async_write(l1 + d * T8, get_noc_addr(gx, dy, A + L1_KV + (d * NKT + PT + c.y) * T8), T8);
                }
            }
            o8_i += 4;
        } else {
            const uint32_t g = code - H_Q - H_KV;
            const uint32_t gx = cra(C_NOCX0 + g);
            const uint32_t l1 = b8 + o8_i * T8;
            for (uint32_t r = 0; r < GT; ++r) {
                noc_async_write(
                    l1, get_noc_addr(gx, c.nocy[r], A + L1_KV + (NKT * HD_T + (PT + c.y) * HD_T) * T8), HD_T * T8);
            }
            o8_i += 4;
        }
    }
    noc_async_writes_flushed();
}

FORCE_INLINE void sync_op(uint32_t& gop) {
    ++gop;
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    *s_ptr(S_NCDONE) = gop;
    asm volatile("fence" ::: "memory");
    wait_ge(S_GO, gop);
}

// Non-blocking background prefetch of up to W_DEPTH (8) weight pages on Row 9 across mbar/op_end/W_ATTN!
C3_HOT uint32_t prefetch_w_issue(uint32_t which, uint32_t l, uint32_t x, uint32_t A) {
    const MmSpec sp = mm_spec(which, x);
    const uint32_t pages = sp.np * sp.nq;
    const uint32_t n_pre = (pages < W_DEPTH) ? pages : W_DEPTH;
    if (n_pre == 0) return 0;
    const uint32_t pb = sp.ct * sp.piece * T8;
    const uint32_t warena = cra(C_WG0 + l);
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
    const uint32_t warena = cra(C_WG0 + l);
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

// Compute row lock-free weight credit & arrival handler (batched initial credits + dual-NoC output handoff!)
C3_HOT void mm_receive(const Core& c, uint32_t which, uint32_t A, uint32_t gop, NState& ns) {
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

    if (which == MM_QKV) {
        qkv_write_noc0(c, A, ns);
    } else if (which == MM_O) {
        fused_rms_ncrisc(c, A + OFF_WO_R, A, gop, ns);
    } else if (which == MM_UP) {
        if (c.x < EAST_X) {
            const uint32_t ntot = 4 * sp.np;
            wait_ge(S_NC_MCAST, ++ns.nc_go);
            row_mcast_noc0(c, EAST_X, A + L1_HG + 4 * sp.p0 * T8, ntot * T8, ns);
        }
    } else if (which == MM_DOWN) {
        fused_rms_ncrisc(c, A + OFF_WD_R, A, gop, ns);
    }
}

C3_HOT void attn_kv_l1_mcast(const Core& c, uint32_t l, uint32_t A, uint32_t kv_l1_base, uint32_t gop, NState& ns) {
    if (c.x >= H_KV) return;
    const uint32_t akv = A + L1_KV;
    const uint32_t fl = (gop << 16) + 1;
    const uint32_t y_own = l % GT;

    cb_point(CB_Q, A + L1_Q, GQA * HD_T, T16);
    cb_point(CB_KV8, akv, 2 * NKT * HD_T, T8);

    if (c.y == y_own) {
        const uint32_t slot = l / GT;
        const uint32_t k_src = kv_l1_base + slot * (2 * HD_T * PT * T8);
        const uint32_t v_src = k_src + (HD_T * PT * T8);
        const uint32_t v_dst = akv + (HD_T * NKT * T8);

        for (uint32_t d = 0; d < HD_T; ++d) {
            const uint32_t src_d = k_src + d * PT * T8;
            const uint32_t dst_d = akv + d * NKT * T8;
            noc_async_write_multicast_loopback_src(
                src_d, mcast_addr(c.colx, c.y_lo, c.colx, c.y_hi, dst_d), PT * T8, GT, false);
        }
        noc_async_write_multicast_loopback_src(
            v_src, mcast_addr(c.colx, c.y_lo, c.colx, c.y_hi, v_dst), HD_T * PT * T8, GT, false);
        noc_async_write_barrier();
        *s_ptr(S_KVF0) = fl;
        mcast_flag(c.colx, c.y_lo, c.colx, c.y_hi, GT - 1, S_SRC_KV, S_KVF0, fl);
    }

    wait_ge(S_KVF0, fl);
    cb_push_back(CB_Q, GQA * HD_T);
    cb_push_back(CB_KV8, 2 * NKT * HD_T);

    // Dual-NoC CTX_G row multicast: cols 0..3 chain on NOC_0 in parallel with cols 7..4 on NOC_1!
    if (c.x < 4) {
        wait_ge(S_NC_MCAST, ++ns.nc_go);
        row_mcast_noc0(c, 4, A + L1_IN0_D + c.x * (GQA * HD_T) * T16, GQA * HD_T * T16, ns);
    }
}

// 99-core W_GEN_IN + fused L0 RMSNorm
C3_OS void gen_in_read(const Core& c, uint32_t step, uint32_t A, uint32_t gop, NState& ns) {
    const uint32_t np = split_we_n(32, c.x);
    const uint32_t n_own = 2 * np;
    const uint32_t c0 = 2 * split_we_0(32, c.x);
    const bool is_act = (c.y == VID_T);
    const uint32_t kin = is_act ? ACT_DIM_T : PATCH_T;
    const uint32_t n16 = 2 * n_own + (is_act ? 0u : 1u);

    cb_point(CB_X32, A + OFF_GI_X32, kin, T32);
    cb_point(CB_W16, A + OFF_GI_W16, n_own * kin, T16);
    cb_point(CB_S16, A + OFF_GI_S16, n16, T16);
    cb_reserve_back(CB_X32, kin);
    cb_reserve_back(CB_W16, n_own * kin);
    cb_reserve_back(CB_S16, n16);

    const uint32_t ax = get_write_ptr(CB_X32);
    const uint32_t aw = get_write_ptr(CB_W16);
    const uint32_t as = get_write_ptr(CB_S16);

    for (uint32_t k = 0; k < kin; ++k) {
        if (is_act) rdp(C_X_ACT, T32, k, ax + k * T32);
        else rdp(C_X_VID, T32, c.y * PATCH_T + k, ax + k * T32);
    }
    const uint32_t w_arg = is_act ? C_W_A2L : C_W_V2L;
    const uint32_t b_arg = is_act ? C_B_A2L : C_B_V2L;
    const uint32_t t_base = step * D_T + c0;
    for (uint32_t j = 0; j < n_own; ++j) {
        const uint32_t col = c0 + j;
        for (uint32_t k = 0; k < kin; ++k) {
            rdp(w_arg, T16, col * kin + k, aw + (j * kin + k) * T16);
        }
        rdp(b_arg, T16, col, as + j * T16);
        rdp(C_TEMB, T16, t_base + j, as + (n_own + j) * T16);
    }
    if (!is_act) rdp(C_VMASK, T16, c.y, as + 2 * n_own * T16);
    noc_async_read_barrier();
    cb_push_back(CB_X32, kin);
    cb_push_back(CB_W16, n_own * kin);
    cb_push_back(CB_S16, n16);
    fused_rms_ncrisc(c, A + OFF_GI_R, A, gop, ns);
}

// 50-core W_GEN_OUT reading XN_G directly from L1_IN0_D (ZERO XN_G DRAM reads!)
C3_OS void gen_out_read(const Core& c, uint32_t A) {
    if (!is_gen_out_core(c.x, c.y)) return;
    const bool is_act = (c.y == VID_T);
    const uint32_t col = c.x;

    cb_point(CB_IN0, A + L1_IN0_D, D_T, T16);
    cb_point(CB_W16, A + OFF_GO_W16, D_T, T16);
    cb_point(CB_S16, A + OFF_GO_S16, 2, T16);
    cb_point(CB_ODE32, A + OFF_GO_S32, 4, T32);

    cb_push_back(CB_IN0, D_T);
    cb_reserve_back(CB_W16, D_T);
    cb_reserve_back(CB_S16, 2);
    cb_reserve_back(CB_ODE32, 4);

    const uint32_t aw = get_write_ptr(CB_W16);
    const uint32_t as16 = get_write_ptr(CB_S16);
    const uint32_t as32 = get_write_ptr(CB_ODE32);

    const uint32_t w_arg = is_act ? C_W_L2A : C_W_L2V;
    const uint32_t b_arg = is_act ? C_B_L2A : C_B_L2V;
    for (uint32_t k = 0; k < D_T; ++k) {
        rdp(w_arg, T16, col * D_T + k, aw + k * T16);
    }
    rdp(b_arg, T16, col, as16);
    if (is_act) {
        rdp(C_AMASK, T16, col, as16 + T16);
        rdp(C_X_ACT, T32, col, as32 + 0 * T32);
        rdp(C_XL_ACT, T32, col, as32 + 1 * T32);
        rdp(C_M0_ACT, T32, col, as32 + 2 * T32);
        rdp(C_M1_ACT, T32, col, as32 + 3 * T32);
    } else {
        rdp(C_VMASK, T16, c.y, as16 + T16);
        const uint32_t idx = c.y * PATCH_T + col;
        rdp(C_X_VID, T32, idx, as32 + 0 * T32);
        rdp(C_XL_VID, T32, idx, as32 + 1 * T32);
        rdp(C_M0_VID, T32, idx, as32 + 2 * T32);
        rdp(C_M1_VID, T32, idx, as32 + 3 * T32);
    }
    noc_async_read_barrier();
    cb_push_back(CB_W16, D_T);
    cb_push_back(CB_S16, 2);
    cb_push_back(CB_ODE32, 4);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    Core c;
    load_core(c);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);

    // Boot-load runtime CTRL_SCHED on ALL cores (needed for num_steps on BRISC, NCRISC, TRISC!)
    cb_reserve_back(CB_CTRL, 1);
    const uint32_t ctrl_addr = get_write_ptr(CB_CTRL);
    rdp(C_CTRL, CTRL_BYTES, 0, ctrl_addr);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_addr);
    const uint32_t num_steps = ctrl[0];
    *s_ptr(S_NSTEPS) = num_steps;
    asm volatile("fence" ::: "memory");
    cb_push_back(CB_CTRL, 1);

    const uint32_t A = cbase(CB_ARENA);
    // Sharded 28L prefix KV L1 cache base: placed right after CB_ARENA's working area?
    // Even cleaner: we allocate a dedicated CB_KV_L1 (see gen_program.py / cg_defs.hpp)!
    const uint32_t kv_l1_base = cbase(CB_KV_L1);

    if (c.y < GT) {
        // Boot-load CB_CONST, CB_ROPE[y], CB_GVEC (compact 8-tile 28L), CB_MASK_G
        cb_reserve_back(CB_CONST, CST_N);
        cb_reserve_back(CB_ROPE, 8);
        cb_reserve_back(CB_GVEC, 8);
        cb_reserve_back(CB_MASK_G, NKT);
        const uint32_t a_cst = get_write_ptr(CB_CONST);
        const uint32_t a_rp  = get_write_ptr(CB_ROPE);
        const uint32_t a_gv  = get_write_ptr(CB_GVEC);
        const uint32_t a_mk  = get_write_ptr(CB_MASK_G);
        for (uint32_t i = 0; i < CST_N; ++i) rdp(C_CONST, T16, i, a_cst + i * T16);
        for (uint32_t d = 0; d < HD_T; ++d) {
            rdp(C_COS_G, T16, c.y * HD_T + d, a_rp + d * T16);
            rdp(C_SIN_G, T16, c.y * HD_T + d, a_rp + (HD_T + d) * T16);
        }
        for (uint32_t d = 0; d < 2 * HD_T; ++d) rdp(C_GVEC, T16, d, a_gv + d * T16);
        for (uint32_t t = 0; t < NKT; ++t) rdp(C_MASK_G, T16, t, a_mk + t * T16);

        // Boot-load our sharded slice of 28L bfp8 prefix K_ALL & V_ALL ONCE into CB_KV_L1!
        if (c.x < H_KV) {
            const uint32_t g = c.x;
            const auto ka = dram(C_K_ALL, T8);
            const auto va = dram(C_V_ALL, T8);
            for (uint32_t l = c.y; l < N_LAYERS; l += GT) {
                const uint32_t slot = l / GT;
                const uint32_t kv_off = l * MAX_PT * NKV_T;
                const uint32_t k_dst = kv_l1_base + slot * (2 * HD_T * PT * T8);
                const uint32_t v_dst = k_dst + (HD_T * PT * T8);
                for (uint32_t d = 0; d < HD_T; ++d) {
                    for (uint32_t t = 0; t < PT; ++t) {
                        noc_async_read_page(kv_off + (g * HD_T + d) * MAX_PT + t, ka, k_dst + (d * PT + t) * T8);
                    }
                }
                for (uint32_t t = 0; t < PT; ++t) {
                    for (uint32_t d = 0; d < HD_T; ++d) {
                        noc_async_read_page(kv_off + (g * MAX_PT + t) * HD_T + d, va, v_dst + (t * HD_T + d) * T8);
                    }
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_CONST, CST_N);
        cb_push_back(CB_ROPE, 8);
        cb_push_back(CB_GVEC, 8);
        cb_push_back(CB_MASK_G, NKT);
    }

    uint32_t gop = 0;
    uint32_t wf_base = 0;
    uint32_t wf_pre = 0;
    NState ns;

    for (uint32_t step = 0; step < num_steps; ++step) {
        // Op 0: W_GEN_IN + fused L0 RMSNorm (Row 9 prefetches Layer 0 W_QKV in background!)
        if (c.y < GT) gen_in_read(c, step, A, gop, ns);
        else if (c.y == WF_Y && wf_pre == 0) wf_pre = prefetch_w_issue(MM_QKV, 0, c.x, A);
        sync_op(gop);

        // 28 Transformer layers (5 ops/layer)
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            // 1. W_QKV + QK-Norm + M-RoPE
            if (c.y < GT) mm_receive(c, MM_QKV, A, gop, ns);
            else if (c.y == WF_Y) {
                feed_w_read(MM_QKV, l, c.x, A, wf_base, wf_pre);
                wait_ge(S_WF_CONS, wf_base);
                wf_pre = prefetch_w_issue(MM_O, l, c.x, A);
            }
            sync_op(gop);

            // 2. W_ATTN (L1-only prefix KV vertical mcast -> 1-pass rt=2 ROW_MOP; Row 9 W_O prefetch flies in bg!)
            if (c.y < GT) attn_kv_l1_mcast(c, l, A, kv_l1_base, gop, ns);
            sync_op(gop);

            // 3. W_O + fused Res + RMS2
            if (c.y < GT) mm_receive(c, MM_O, A, gop, ns);
            else if (c.y == WF_Y) {
                feed_w_read(MM_O, l, c.x, A, wf_base, wf_pre);
                wait_ge(S_WF_CONS, wf_base);
                wf_pre = prefetch_w_issue(MM_UP, l, c.x, A);
            }
            sync_op(gop);

            // 4. W_UP (CT=4, ReLU^2 -> bfp8 L1_HG)
            if (c.y < GT) mm_receive(c, MM_UP, A, gop, ns);
            else if (c.y == WF_Y) {
                feed_w_read(MM_UP, l, c.x, A, wf_base, wf_pre);
                wait_ge(S_WF_CONS, wf_base);
                wf_pre = prefetch_w_issue(MM_DOWN, l, c.x, A);
            }
            sync_op(gop);

            // 5. W_DOWN + fused Res + RMS1 (or W_RMS_FIN on l==27)
            if (c.y < GT) mm_receive(c, MM_DOWN, A, gop, ns);
            else if (c.y == WF_Y) {
                feed_w_read(MM_DOWN, l, c.x, A, wf_base, wf_pre);
                wf_pre = 0;
                if (l + 1 < N_LAYERS) {
                    wait_ge(S_WF_CONS, wf_base);
                    wf_pre = prefetch_w_issue(MM_QKV, l + 1, c.x, A);
                } else if (step + 1 < num_steps) {
                    wait_ge(S_WF_CONS, wf_base);
                    wf_pre = prefetch_w_issue(MM_QKV, 0, c.x, A);
                }
            }
            sync_op(gop);
        }

        // Op 141: W_GEN_OUT (reads XN_G from L1_IN0_D!)
        if (c.y < GT) gen_out_read(c, A);
        sync_op(gop);
    }

    noc_async_read_set_trid(0);
    noc_async_full_barrier();
}
