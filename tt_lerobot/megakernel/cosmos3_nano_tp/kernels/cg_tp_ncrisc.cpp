// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (C3N_GEN_DENOISE_TP) NCRISC (NoC-0):
//   - Dual-NoC WF_Y=9 bank-local DRAM weight reader + Row-9 Dual-NoC Fabric AllReduce gather!
//   - 1-pass 2-head W_ATTN reading sharded prefix K_ALL/V_ALL + Dual-NoC bidirectional 1-hop rings
#include "api/dataflow/dataflow_api.h"
#include "cg_tp_defs.hpp"
#include "../../fabric_tp/kernels/fabric_tp.hpp"

using namespace c3n;
using namespace cg_tp;

namespace {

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
    uint32_t nocx[NCOL];
    uint32_t nocy[GRID_Y];
    uint32_t y_lo, y_hi;
    uint32_t qkv_pack;
    uint32_t nx_pos;
    uint32_t sender_k;
    bool is_sender() const { return sender_k < N_SENDERS; }
};

C3_OS void load_core(Core& c) {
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
    for (uint32_t i = 0; i < NCOL; ++i) c.nocx[i] = cra(C_NOCX0 + i);
    for (uint32_t i = 0; i < GRID_Y; ++i) c.nocy[i] = rta(R_NOCY0 + i);
    c.qkv_pack = rta(R_QKV_PACK);
    const uint32_t ny0 = c.nocy[0], ny1 = c.nocy[GT - 1];
    c.y_lo = (ny0 < ny1) ? ny0 : ny1;
    c.y_hi = (ny0 < ny1) ? ny1 : ny0;
    c.nx_pos = c.nocx[(c.x + 1 == NCOL) ? 0u : (c.x + 1)];
    c.sender_k = sender_k_of(c.x, c.y);
}

constexpr uint32_t OP_WORDS = sizeof(Op) / 4;
constexpr uint32_t LAY_WORDS = sizeof(Lay) / 4;
static_assert(OP_WORDS + LAY_WORDS <= S_WORDS - S_SHARE, "S_SHARE overflow");

FORCE_INLINE void share_oplay(const Op& o, const Lay& L, uint32_t gop) {
    volatile tt_l1_ptr uint32_t* d = s_ptr(S_SHARE);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(&o);
    for (uint32_t i = 0; i < OP_WORDS; ++i) d[i] = s[i];
    s = reinterpret_cast<const uint32_t*>(&L);
    for (uint32_t i = 0; i < LAY_WORDS; ++i) d[OP_WORDS + i] = s[i];
    asm volatile("fence" ::: "memory");
    *s_ptr(S_OPK) = gop + 1;
}

template <uint32_t SEG_MODE>
C3_HOT void ring_pos_x(const Core& c, uint32_t buf_base, uint32_t& rtag) {
    const uint32_t tag = ++rtag;
    wait_ge(S_RING_GO, tag);
    const uint32_t ry = c.nocy[c.y];
    const uint32_t dst_x = c.nx_pos;
    const uint32_t tbase = tag << 4;
    for (uint32_t r = 0; r < RING_POS; ++r) {
        if (r > 0) wait_ge(S_RP0 + r, tbase + r);
        const uint32_t seg = (c.x + NCOL - r) % NCOL;
        uint32_t off = 0, bytes = 0;
        if constexpr (SEG_MODE == 0) {
            off = seg * T32;
            bytes = T32;
        } else if constexpr (SEG_MODE == 1) {
            off = (2 * split_we_0(D_T / 2, seg)) * T16;
            bytes = (2 * split_we_n(D_T / 2, seg)) * T16;
        } else if constexpr (SEG_MODE == 2) {
            off = (4 * split_we_0(GU_NG, seg)) * T8;
            bytes = (4 * split_we_n(GU_NG, seg)) * T8;
        } else {
            if (seg < ATTN_COLS) {
                off = (seg * 2u * HD_T) * T16;
                bytes = (2u * HD_T) * T16;
            }
        }
        if (bytes) {
            noc_async_write(buf_base + off, get_noc_addr(dst_x, ry, buf_base + off), bytes);
            noc_async_writes_flushed();
        }
        *s_ptr(S_SRC_RP) = tbase + r + 1;
        noc_async_write(s_addr(S_SRC_RP), get_noc_addr(dst_x, ry, s_addr(S_RP0 + r + 1)), 4);
        noc_async_writes_flushed();
    }
    wait_ge(S_RP0 + RING_POS, tbase + RING_POS);
}

C3_HOT void fused_rms_ncrisc(const Core& c, const Lay& L, uint32_t A, uint32_t& rtag) {
    cb_point(CB_R, A + L.r, NCOL, T32);
    cb_reserve_back(CB_R, NCOL);
    const uint32_t t1 = rtag + 1;
    ring_pos_x<0>(c, A + L.r, rtag);
    wait_ge(S_RN0 + RING_NEG, (t1 << 4) + RING_NEG);
    cb_push_back(CB_R, NCOL);
    ring_pos_x<1>(c, A + L1_IN0_D, rtag);
}

C3_HOT void qkv_ring_ncrisc(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t& rtag) {
    const uint32_t tag = ++rtag;
    wait_ge(S_RING_GO, tag);
    const uint32_t np = mm_pairs(o, c.x);
    const uint32_t ry = c.nocy[c.y];
    const uint32_t base_l1 = A + L.o16;

    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t code = (c.qkv_pack >> (6 * s)) & 63u;
        if (code >= 40u) {
            const uint32_t g = code - 40u;
            const uint32_t l1 = base_l1 + (4 * s) * T16;
            const uint32_t dstv = A + L1_KV + (NKT * HD_T + (PT + c.y) * HD_T) * T16;
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                const uint32_t gx = c.nocx[2u * g + sub];
                noc_async_write(l1, get_noc_addr(gx, ry, dstv), HD_T * T16);
                noc_async_writes_flushed();
                *s_ptr(S_SRC_RP) = tag;
                noc_async_write(s_addr(S_SRC_RP), get_noc_addr(gx, ry, s_addr(S_KV_ARR_V)), 4);
                noc_async_writes_flushed();
            }
        }
    }

    if (c.x < ATTN_COLS) {
        wait_ge(S_KV_ARR_K, tag);
        wait_ge(S_KV_ARR_V, tag);
        const uint32_t dst_y = c.nocy[(c.y + 1 == GT) ? 0u : (c.y + 1)];
        const uint32_t tbase = tag << 4;
        for (uint32_t r = 0; r < VRING_POS; ++r) {
            if (r > 0) wait_ge(S_RP0 + r, tbase + r);
            const uint32_t seg = (c.y + GT - r) % GT;
            for (uint32_t d = 0; d < HD_T; ++d) {
                const uint32_t koff = A + L1_KV + (d * NKT + PT + seg) * T16;
                noc_async_write(koff, get_noc_addr(c.colx, dst_y, koff), T16);
            }
            const uint32_t voff = A + L1_KV + (NKT * HD_T + (PT + seg) * HD_T) * T16;
            noc_async_write(voff, get_noc_addr(c.colx, dst_y, voff), HD_T * T16);
            noc_async_writes_flushed();
            *s_ptr(S_SRC_RP) = tbase + r + 1;
            noc_async_write(s_addr(S_SRC_RP), get_noc_addr(c.colx, dst_y, s_addr(S_RP0 + r + 1)), 4);
            noc_async_writes_flushed();
        }
        wait_ge(S_RP0 + VRING_POS, tbase + VRING_POS);
    }
}

C3_HOT void mm_receive(
    const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t gop, uint32_t& rtag, uint32_t& ar_seq) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) return;
    const uint32_t nq = mm_nq(o);
    const uint32_t pt = mm_page_tiles(o);
    const uint32_t wpages = np * nq;
    const uint32_t icb = o.in0_8 ? CB_IN08 : CB_IN0;
    const uint32_t itb = o.in0_8 ? T8 : T16;

    cb_point(icb, A + L.in0, o.kt, itb);
    cb_push_back(icb, o.kt);

    cb_point(CB_W8, A + L.w, L.w_slots * pt, T8);
    bool wait_gvec = (o.what == W_QKV);
    if (wait_gvec) {
        cb_point(CB_S16, A + L.s16, 8, T16);
    }

    const uint32_t fl = gop << 16;
    const uint32_t init_c = (L.w_slots < wpages) ? L.w_slots : wpages;
    if (init_c > 0) inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y, init_c);
    uint32_t wc = init_c, wp = 0;
    while (wp < wpages || wait_gvec) {
        if (wc < wpages && cb_free(CB_W8) >= (wc - wp + 1) * pt) {
            inc_w(c.wfx, c.wfy, S_W_RDY0 + c.y);
            ++wc;
        }
        if (wp < wc && s_read(S_W_VAL) >= fl + wp + 1) {
            cb_push_back(CB_W8, pt);
            ++wp;
        }
        if (wait_gvec && s_read(S_GVEC) >= fl + 1) {
            cb_push_back(CB_S16, 8);
            wait_gvec = false;
        }
    }

    if (o.what == W_O || o.what == W_DOWN) {
        ++ar_seq;
        wait_ge(S_AR_GO, ar_seq);
        constexpr uint32_t AR_IN_CB = AR_BFP8 ? CB_IN08 : CB_S16;
        cb_point(AR_IN_CB, A + L.ar, TP_SIZE * MAX_OWN, AR_TILE_BYTES);
        cb_push_back(AR_IN_CB, TP_SIZE * MAX_OWN);
        fused_rms_ncrisc(c, L, A, rtag);
    } else if (o.what == W_GU) {
        ring_pos_x<2>(c, A + L1_HG, rtag);
    } else if (o.what == W_QKV) {
        qkv_ring_ncrisc(o, c, L, A, rtag);
    }
}

C3_HOT uint32_t prefetch_w_issue(const Op& o, const Core& c, uint32_t A) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq;
    const uint32_t n_pre = (pages < W_DEPTH) ? pages : W_DEPTH;
    if (n_pre == 0) return 0;
    const uint32_t pb = mm_page_bytes(o);
    const uint32_t warena = cra(C_WG0 + o.layer);
    const uint32_t off = mm_arena_off(o);
    const bool is_west = (c.x < EAST_X);
    const uint32_t lx = is_west ? c.x : (c.x - EAST_X);
    const uint32_t p0 = mm_pair0(o, c.x);
    const uint32_t local_p0 = is_west ? p0 : (p0 - (o.np >> 1));
    const uint32_t slot0 = local_p0 * (nq >> 2);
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
        noc_async_read_set_trid(1 + (i & 7u));
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, warena + off + slot * pb),
            A + (i & 7u) * pb, pb);
    }
    noc_async_read_set_trid(0);
    return n_pre;
}

C3_HOT void feed_w_read(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t& wf_base, uint32_t pre_issued) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq;
    if (pages == 0) return;
    const uint32_t pb = mm_page_bytes(o);
    const uint32_t warena = cra(C_WG0 + o.layer);
    const uint32_t off = mm_arena_off(o);
    const bool is_west = (c.x < EAST_X);
    const uint32_t lx = is_west ? c.x : (c.x - EAST_X);
    const uint32_t p0 = mm_pair0(o, c.x);
    const uint32_t local_p0 = is_west ? p0 : (p0 - (o.np >> 1));
    const uint32_t slot0 = local_p0 * (nq >> 2);
    constexpr uint32_t BANKS[8] = {
        get_compile_time_arg_val(CT_B0 + 0), get_compile_time_arg_val(CT_B0 + 1),
        get_compile_time_arg_val(CT_B0 + 2), get_compile_time_arg_val(CT_B0 + 3),
        get_compile_time_arg_val(CT_B4 + 0), get_compile_time_arg_val(CT_B4 + 1),
        get_compile_time_arg_val(CT_B4 + 2), get_compile_time_arg_val(CT_B4 + 3),
    };
    const uint32_t b_base = is_west ? 0u : 4u;
    const uint32_t s0 = A + L.stage;

    uint32_t issued = pre_issued, completed = 0;
    while (completed < pages) {
        while (issued < pages && (issued - completed) < W_DEPTH &&
               (issued < W_DEPTH || s_read(S_WF_CONS) >= wf_base + issued + 1 - W_DEPTH)) {
            const uint32_t bank = BANKS[b_base + ((lx + issued) & 3u)];
            const uint32_t slot = slot0 + (issued >> 2);
            noc_async_read_set_trid(1 + (issued & 7u));
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, warena + off + slot * pb),
                s0 + (issued & 7u) * pb, pb);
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

C3_HOT void attn_read(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t gop, uint32_t& rtag) {
    if (c.x < ATTN_COLS) {
        const uint32_t g = c.x >> 1;
        const uint32_t kv_layer_off = o.layer * MAX_PT * NKV_TP;
        const uint32_t akv = A + L.kv;
        const uint32_t fl = (gop << 16) + 1;

        cb_point(CB_Q, A + L.q, 2u * HD_T, T16);
        cb_point(CB_KV, akv, 2u * NKT * HD_T, T16);

        if (c.y == 0) {
            const auto ka = dram(C_K_ALL, T16);
            for (uint32_t t = 0; t < PT; ++t) {
                for (uint32_t d = 0; d < HD_T; ++d) {
                    noc_async_read_page(kv_layer_off + t * NKV_TP + g * HD_T + d, ka, akv + (d * NKT + t) * T16);
                }
            }
            noc_async_read_barrier();
            for (uint32_t d = 0; d < HD_T; ++d) {
                const uint32_t addr = akv + (d * NKT) * T16;
                noc_async_write_multicast(
                    addr, mcast_addr(c.colx, c.y_lo, c.colx, c.y_hi, addr), PT * T16, GT - 1, false);
            }
            noc_async_write_barrier();
            *s_ptr(S_KVF0) = fl;
            mcast_flag(c.colx, c.y_lo, c.colx, c.y_hi, GT - 1, S_SRC_KV, S_KVF0, fl);
        } else if (c.y == 1) {
            const auto va = dram(C_V_ALL, T16);
            const uint32_t v_base = akv + (NKT * HD_T) * T16;
            for (uint32_t t = 0; t < PT; ++t) {
                for (uint32_t d = 0; d < HD_T; ++d) {
                    noc_async_read_page(kv_layer_off + t * NKV_TP + g * HD_T + d, va, v_base + (t * HD_T + d) * T16);
                }
            }
            noc_async_read_barrier();
            noc_async_write_multicast(
                v_base, mcast_addr(c.colx, c.y_lo, c.colx, c.y_hi, v_base), PT * HD_T * T16, GT - 1, false);
            noc_async_write_barrier();
            *s_ptr(S_KVF1) = fl;
            mcast_flag(c.colx, c.y_lo, c.colx, c.y_hi, GT - 1, S_SRC_KV, S_KVF1, fl);
        }

        wait_ge(S_KVF0, fl);
        wait_ge(S_KVF1, fl);
        cb_push_back(CB_Q, 2u * HD_T);
        cb_push_back(CB_KV, 2u * NKT * HD_T);
    }
    ring_pos_x<3>(c, A + L1_IN0_D, rtag);
}

C3_OS void gen_in_read(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t& rtag) {
    const uint32_t r = c.y;
    const uint32_t n_own = 2 * split_we_n(D_T / 2, c.x);
    const uint32_t c0 = 2 * split_we_0(D_T / 2, c.x);
    const bool is_act = (r == VID_T);
    const uint32_t kin = is_act ? ACT_DIM_T : PATCH_T;
    const uint32_t n16 = 2 * n_own + (is_act ? 0u : 1u);

    cb_point(CB_X32, A + L.x32, kin, T32);
    cb_point(CB_W16, A + L.w, n_own * kin, T16);
    cb_point(CB_S16, A + L.s16, n16, T16);
    cb_reserve_back(CB_X32, kin);
    cb_reserve_back(CB_W16, n_own * kin);
    cb_reserve_back(CB_S16, n16);

    const uint32_t ax = get_write_ptr(CB_X32);
    const uint32_t aw = get_write_ptr(CB_W16);
    const uint32_t as = get_write_ptr(CB_S16);

    for (uint32_t k = 0; k < kin; ++k) {
        if (is_act) {
            rdp(C_X_ACT, T32, k, ax + k * T32);
        } else {
            rdp(C_X_VID, T32, r * PATCH_T + k, ax + k * T32);
        }
    }
    const uint32_t w_arg = is_act ? C_W_A2L : C_W_V2L;
    const uint32_t b_arg = is_act ? C_B_A2L : C_B_V2L;
    const uint32_t t_base = o.step * D_T + c0;
    for (uint32_t j = 0; j < n_own; ++j) {
        const uint32_t col = c0 + j;
        for (uint32_t k = 0; k < kin; ++k) {
            rdp(w_arg, T16, col * kin + k, aw + (j * kin + k) * T16);
        }
        rdp(b_arg, T16, col, as + j * T16);
        rdp(C_TEMB, T16, t_base + j, as + (n_own + j) * T16);
    }
    if (!is_act) rdp(C_VMASK, T16, r, as + 2 * n_own * T16);
    noc_async_read_barrier();
    cb_push_back(CB_X32, kin);
    cb_push_back(CB_W16, n_own * kin);
    cb_push_back(CB_S16, n16);

    fused_rms_ncrisc(c, L, A, rtag);
}

C3_OS void gen_out_read(const Op& o, const Core& c, const Lay& L, uint32_t A) {
    const bool is_act = (c.y == VID_T);
    const uint32_t r = c.y;
    const uint32_t col = c.x;

    cb_point(CB_IN0, A + L.in0, D_T, T16);
    cb_push_back(CB_IN0, D_T);

    cb_point(CB_W16, A + L.w, D_T, T16);
    cb_point(CB_S16, A + L.s16, 2, T16);
    cb_point(CB_S32, A + L.s32, 4, T32);
    cb_reserve_back(CB_W16, D_T);
    cb_reserve_back(CB_S16, 2);
    cb_reserve_back(CB_S32, 4);

    const uint32_t aw = get_write_ptr(CB_W16);
    const uint32_t as16 = get_write_ptr(CB_S16);
    const uint32_t as32 = get_write_ptr(CB_S32);

    const uint32_t w_arg = is_act ? C_W_L2A : C_W_L2V;
    const uint32_t b_arg = is_act ? C_B_L2A : C_B_L2V;
    const auto acc_w = dram(w_arg, T16);
    for (uint32_t k = 0; k < D_T; ++k) {
        noc_async_read_page(col * D_T + k, acc_w, aw + k * T16);
    }
    rdp(b_arg, T16, col, as16);
    if (is_act) {
        rdp(C_AMASK, T16, col, as16 + T16);
        rdp(C_X_ACT, T32, col, as32 + 0 * T32);
        rdp(C_XL_ACT, T32, col, as32 + 1 * T32);
        rdp(C_M0_ACT, T32, col, as32 + 2 * T32);
        rdp(C_M1_ACT, T32, col, as32 + 3 * T32);
    } else {
        rdp(C_VMASK, T16, r, as16 + T16);
        const uint32_t idx = r * PATCH_T + col;
        rdp(C_X_VID, T32, idx, as32 + 0 * T32);
        rdp(C_XL_VID, T32, idx, as32 + 1 * T32);
        rdp(C_M0_VID, T32, idx, as32 + 2 * T32);
        rdp(C_M1_VID, T32, idx, as32 + 3 * T32);
    }
    noc_async_read_barrier();
    cb_push_back(CB_W16, D_T);
    cb_push_back(CB_S16, 2);
    cb_push_back(CB_S32, 4);
}

FORCE_INLINE bool is_gen_out_core(const Core& c) {
    return (c.y < VID_T && c.x < PATCH_T) || (c.y == VID_T && c.x < ACT_DIM_T);
}

C3_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A, const volatile tt_l1_ptr uint32_t* ctrl) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) d[i] = 0;
    uint32_t kind = K_NOP;
    if (o.kind == K_MM) {
        kind = (c.y < o.nb && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_GEN_IN) {
        kind = (c.y < GT) ? K_GEN_IN : K_NOP;
    } else if (o.kind == K_ATTN) {
        kind = (c.y < GT && c.x < ATTN_COLS) ? K_ATTN : K_NOP;
    } else if (o.kind == K_GEN_OUT) {
        kind = is_gen_out_core(c) ? K_GEN_OUT : K_NOP;
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
    d[OD_LAYER] = o.layer;
    d[OD_STEP] = o.step;
    d[OD_KT] = o.kt;
    d[OD_PIECE] = o.piece;
    if (o.kind == K_MM) {
        d[OD_NP] = mm_pairs(o, c.x);
        d[OD_P0] = mm_pair0(o, c.x);
    }
    d[OD_EPI] = o.epi;
    d[OD_CT] = o.ct;
    d[OD_WSLOTS] = L.w_slots;
    uint32_t flags = o.in0_8 ? 1u : 0u;
    if (o.what == W_DOWN) flags |= 2u;
    if (o.what == W_DOWN && o.layer == N_LAYERS - 1) flags |= 4u;
    d[OD_FLAGS] = flags;
    const uint32_t off[OA_N] = {L.in0, L.w, L.s16, L.s32, L.o8, L.o16, L.o32, L.x32, L.scr,
                                L.r,   L.d, L.q,   L.kv,  L.ss, L.p,   L.m,   L.op_, L.ar};
    for (uint32_t i = 0; i < OA_N; ++i) d[OD_A + i] = A + off[i];
    if (kind == K_GEN_OUT) {
        const uint32_t sb = CTRL_HEADER_WORDS + CTRL_WORDS_PER_STEP * o.step;
        for (uint32_t j = 0; j < 9; ++j) d[OD_SCH0 + j] = ctrl[sb + j];
    }
    cb_push_back(CB_OPD, 1);
}

C3_OS void push_done() {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    d[OD_KIND] = K_DONE;
    cb_push_back(CB_OPD, 1);
}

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
    const uint32_t ctrl_addr = cbase(CB_CTRL);
    rdp(C_CTRL, CTRL_BYTES, 0, ctrl_addr);
    if (c.y < GT) {
        cb_reserve_back(CB_ROPE, 2 * HD_T);
        const uint32_t ar = get_write_ptr(CB_ROPE);
        for (uint32_t d = 0; d < HD_T; ++d) {
            rdp(C_COS_G, T16, c.y * HD_T + d, ar + d * T16);
            rdp(C_SIN_G, T16, c.y * HD_T + d, ar + (HD_T + d) * T16);
        }
        if (c.x < ATTN_COLS) {
            cb_reserve_back(CB_MASK_G, NKT);
            const uint32_t am = get_write_ptr(CB_MASK_G);
            for (uint32_t t = 0; t < NKT; ++t) rdp(C_MASK_G, T16, t, am + t * T16);
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(CB_CONST, CST_N);
    if (c.y < GT) {
        cb_push_back(CB_ROPE, 2 * HD_T);
        if (c.x < ATTN_COLS) cb_push_back(CB_MASK_G, NKT);
    }

    volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_addr);
    const uint32_t num_steps = ctrl[0];
    *s_ptr(S_NSTEPS) = num_steps;
    asm volatile("fence" ::: "memory");

    const uint32_t A = cbase(CB_ARENA);
    uint32_t wf_base = 0;
    uint32_t pre_issued = 0;
    uint32_t rtag = 0;
    uint32_t ar_seq = 0;
    uint32_t gop = 0;

    fabric_tp::ArNcriscState ar_st;
    if (c.is_sender()) {
        if constexpr (AR_BFP8) {
            uint32_t all_east_x[4] = {};
            for (uint32_t cc = 0; cc < TP_SIZE; ++cc) all_east_x[cc] = cra(C_EASTX0 + cc);
            fabric_tp::ar_ncrisc_init_bfp8(ar_st, TP_SIZE, MY_COORD, c.sender_k, D_T / 2u, NCOL, all_east_x);
        } else {
            fabric_tp::ar_ncrisc_init(ar_st, TP_SIZE, MY_COORD, c.sender_k, D_T / 2u, NCOL, EAST_X);
        }
    }

    constexpr uint32_t op_lim = OPS_PER_STEP;
    auto find_next_mm = [&](uint32_t cur_op, uint32_t cur_step, Op& nxt) -> bool {
        for (uint32_t nop = cur_op + 1; nop < op_lim; ++nop) {
            Op cand = describe(nop, cur_step);
            if (cand.kind == K_MM) {
                nxt = cand;
                return true;
            }
        }
        if (cur_step + 1 < num_steps && OP_L0 < op_lim) {
            nxt = describe(OP_L0, cur_step + 1);
            return nxt.kind == K_MM;
        }
        return false;
    };

    for (uint32_t step = 0; step < num_steps; ++step) {
        for (uint32_t op = 0; op < op_lim; ++op, ++gop) {
            const Op o = describe(op, step);
            const Lay L = layout(o);
            share_oplay(o, L, gop);
            push_opd(o, L, c, A, ctrl);
            switch (o.kind) {
                case K_MM:
                    if (c.y < o.nb) {
                        mm_receive(o, c, L, A, gop, rtag, ar_seq);
                    } else if (c.y == WF_Y) {
                        feed_w_read(o, c, L, A, wf_base, pre_issued);
                        pre_issued = 0;
                        wait_ge(S_WF_CONS, wf_base);
                        if (o.what == W_O || o.what == W_DOWN) {
                            ++ar_seq;
                            if (c.is_sender()) {
                                wait_ge(S_AR_START, ar_seq);
                                if constexpr (AR_BFP8) {
                                    fabric_tp::ar_ncrisc_gather_pipelined_bfp8(
                                        ar_st,
                                        GT,
                                        A + L.ar + MY_COORD * AR_SLOT_BYTES,
                                        A + AR_STAGE_OFF,
                                        c.nocx,
                                        c.nocy,
                                        s_ptr(S_AR_PROD),
                                        s_ptr(S_AR_CONS),
                                        s_ptr(S_COL_RDY0),
                                        STRIDE / 4u,
                                        ar_seq * GT);
                                } else {
                                    fabric_tp::ar_ncrisc_gather_pipelined(
                                        ar_st,
                                        GT,
                                        A + L.ar + MY_COORD * AR_SLOT_BYTES,
                                        A + AR_STAGE_OFF,
                                        c.nocx,
                                        c.nocy,
                                        s_ptr(S_AR_PROD),
                                        s_ptr(S_AR_CONS),
                                        s_ptr(S_COL_RDY0),
                                        STRIDE / 4u,
                                        ar_seq * GT);
                                }
                            }
                        }
                        Op nxt;
                        if (find_next_mm(op, step, nxt)) {
                            pre_issued = prefetch_w_issue(nxt, c, A);
                        }
                    }
                    break;
                case K_ATTN:
                    if (c.y < GT) attn_read(o, c, L, A, gop, rtag);
                    break;
                case K_GEN_IN:
                    if (c.y < GT) {
                        gen_in_read(o, c, L, A, rtag);
                    } else if (c.y == WF_Y && step == 0 && pre_issued == 0) {
                        Op nxt;
                        if (find_next_mm(op, step, nxt)) pre_issued = prefetch_w_issue(nxt, c, A);
                    }
                    break;
                case K_GEN_OUT:
                    if (is_gen_out_core(c)) gen_out_read(o, c, L, A);
                    break;
                default: break;
            }
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            *s_ptr(S_NCDONE) = gop + 1;
            wait_ge(S_GO, gop + 1);
        }
    }
    push_done();
    noc_async_full_barrier();
}
