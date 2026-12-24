// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (C3N_PREFIX) v2 NCRISC (NoC 0):
//   - Boot-loads CB_CONST, static CB_ROPE (cos_p/sin_p[y]), & static CB_MASK_P (mask_2d[y, 0..PT-1])
//   - W_EMBED lookup + tilize directly for n_own = 10/12/14 tiles + fused L0 RMSNorm ring!
//   - Dual-NoC WF_Y=9: 50/50 West/East bank-local depth-8 trid DRAM reader (~414 GB/s!)
//   - Zero-DRAM L1->L1 Dual-NoC bidirectional 1-hop rings for XN_U, CTX_U, H_U, K_U, V_U + DRAM dump of V_ALL!
#include "api/dataflow/dataflow_api.h"
#include "cp_defs.hpp"

using namespace c3n;
using namespace cp;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
C3_NOINL void rdp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_read_page(page, dram(arg, z), l1);
}
C3_NOINL void wrp(uint32_t arg, uint32_t z, uint32_t page, uint32_t l1) {
    noc_async_write_page(page, dram(arg, z), l1);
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
    uint32_t x, y, lin, wfx, wfy, hubx, huby, colx, rowx0, rowx1, gx0, gy0, gx1, gy1;
    uint32_t nocy[GRID_Y];
    uint32_t qkv_pack;
    uint32_t nx_pos;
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
    for (uint32_t i = 0; i < GRID_Y; ++i) {
        c.nocy[i] = rta(R_NOCY0 + i);
    }
    c.qkv_pack = rta(R_QKV_PACK);
    c.nx_pos = cra(C_NOCX0 + ((c.x + 1 == NCOL) ? 0u : (c.x + 1)));
}

constexpr uint32_t OP_WORDS = sizeof(Op) / 4;
constexpr uint32_t LAY_WORDS = sizeof(Lay) / 4;
static_assert(OP_WORDS + LAY_WORDS <= S_WORDS - S_SHARE, "S_SHARE overflow");

FORCE_INLINE void share_oplay(const Op& o, const Lay& L, uint32_t op) {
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
    *s_ptr(S_OPK) = op + 1;
}

C3_OS void ring_pos_x(uint32_t seg_mode, const Core& c, uint32_t buf_base, uint32_t& rtag) {
    const uint32_t tag = ++rtag;
    wait_ge(S_RING_GO, tag);
    const uint32_t ry = c.nocy[c.y];
    const uint32_t dst_x = c.nx_pos;
    const uint32_t tbase = tag << 4;
    for (uint32_t r = 0; r < RING_POS; ++r) {
        if (r > 0) {
            wait_ge(S_RP0 + r, tbase + r);
        }
        const uint32_t seg = (c.x + NCOL - r) % NCOL;
        uint32_t off = 0, bytes = 0;
        if (seg_mode == 0) {
            off = seg * T32;
            bytes = T32;
        } else if (seg_mode == 1) {
            off = (2 * split_we_0(D_T / 2, seg)) * T16;
            bytes = (2 * split_we_n(D_T / 2, seg)) * T16;
        } else if (seg_mode == 2) {
            off = (4 * split_we_0(I_T / 4, seg)) * T8;
            bytes = (4 * split_we_n(I_T / 4, seg)) * T8;
        } else if (seg < H_KV) {
            off = (seg * GQA * HD_T) * T16;
            bytes = (GQA * HD_T) * T16;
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

C3_OS void fused_rms_ncrisc(const Core& c, const Lay& L, uint32_t A, uint32_t& rtag) {
    cb_point(CB_R, A + L.r, NCOL, T32);
    cb_reserve_back(CB_R, NCOL);
    const uint32_t t1 = rtag + 1;
    ring_pos_x(0, c, A + L.r, rtag);
    wait_ge(S_RN0 + RING_NEG, (t1 << 4) + RING_NEG);
    cb_push_back(CB_R, NCOL);
    ring_pos_x(1, c, A + L1_IN0_D, rtag);
}

// W_QKV post-mbar NCRISC: write V heads to DRAM V_ALL + L1 (g, c.y), then +Y vertical ring on layers 0..34!
C3_HOT void qkv_ring_ncrisc(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t& rtag) {
    const uint32_t tag = ++rtag;
    wait_ge(S_RING_GO, tag);
    const uint32_t np = mm_pairs(o, c.x);
    const uint32_t ry = c.nocy[c.y];
    const uint32_t base_l1 = A + L.o16;
    const uint32_t kv_layer_off = o.layer * MAX_PT * NKV_T;
    const bool is_l35 = (o.layer == N_LAYERS - 1);

    for (uint32_t s = 0; s < np; ++s) {
        const uint32_t code = (c.qkv_pack >> (6 * s)) & 63u;
        if (code >= 40u) {
            const uint32_t g = code - 40u;
            const uint32_t l1 = base_l1 + (4 * s) * T16;
            // Write V to DRAM C_V_ALL for Stage 2!
            for (uint32_t d = 0; d < HD_T; ++d) {
                wrp(C_V_ALL, T16, kv_layer_off + c.y * NKV_T + g * HD_T + d, l1 + d * T16);
            }
            if (!is_l35) {
                const uint32_t gx = cra(C_NOCX0 + g);
                const uint32_t dstv = A + L1_KV + (PT * HD_T + c.y * HD_T) * T16;
                noc_async_write(l1, get_noc_addr(gx, ry, dstv), HD_T * T16);
                noc_async_writes_flushed();
                *s_ptr(S_SRC_RP) = tag;
                noc_async_write(s_addr(S_SRC_RP), get_noc_addr(gx, ry, s_addr(S_KV_ARR_V)), 4);
                noc_async_writes_flushed();
            }
        }
    }

    if (!is_l35 && c.x < H_KV) {
        wait_ge(S_KV_ARR_K, tag);
        wait_ge(S_KV_ARR_V, tag);
        const uint32_t dst_y = c.nocy[(c.y + 1 == PT) ? 0u : (c.y + 1)];
        const uint32_t tbase = tag << 4;
        for (uint32_t r = 0; r < VRING_POS; ++r) {
            if (r > 0) {
                wait_ge(S_RP0 + r, tbase + r);
            }
            const uint32_t seg = (c.y + PT - r) % PT;
            for (uint32_t d = 0; d < HD_T; ++d) {
                const uint32_t koff = A + L1_KV + (d * PT + seg) * T16;
                noc_async_write(koff, get_noc_addr(c.colx, dst_y, koff), T16);
            }
            const uint32_t voff = A + L1_KV + (PT * HD_T + seg * HD_T) * T16;
            noc_async_write(voff, get_noc_addr(c.colx, dst_y, voff), HD_T * T16);
            noc_async_writes_flushed();
            *s_ptr(S_SRC_RP) = tbase + r + 1;
            noc_async_write(s_addr(S_SRC_RP), get_noc_addr(c.colx, dst_y, s_addr(S_RP0 + r + 1)), 4);
            noc_async_writes_flushed();
        }
        wait_ge(S_RP0 + VRING_POS, tbase + VRING_POS);
    }
}

C3_HOT void mm_receive(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t op, uint32_t& rtag) {
    const uint32_t np = mm_pairs(o, c.x);
    if (np == 0) {
        return;
    }
    const uint32_t nq = mm_nq(o);
    const uint32_t pt = W_PAGE_TILES;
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

    const uint32_t fl = op << 16;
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
        fused_rms_ncrisc(c, L, A, rtag);
    } else if (o.what == W_GU) {
        ring_pos_x(2, c, A + L1_HG, rtag);
    } else if (o.what == W_QKV) {
        qkv_ring_ncrisc(o, c, L, A, rtag);
    }
}

C3_HOT uint32_t prefetch_w_issue(const Op& o, const Core& c, uint32_t A) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq;
    const uint32_t n_pre = (pages < W_DEPTH) ? pages : W_DEPTH;
    if (n_pre == 0) {
        return 0;
    }
    const uint32_t warena = cra(C_WU0 + o.layer);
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
            get_noc_addr_from_bank_id<true>(bank, warena + off + slot * W_PAGE_BYTES),
            A + (i & 7u) * W_PAGE_BYTES, W_PAGE_BYTES);
    }
    noc_async_read_set_trid(0);
    return n_pre;
}

C3_HOT void feed_w_read(const Op& o, const Core& c, const Lay& L, uint32_t A, uint32_t& wf_base, uint32_t pre_issued) {
    const uint32_t nq = mm_nq(o), np = mm_pairs(o, c.x), pages = np * nq;
    if (pages == 0) {
        return;
    }
    const uint32_t warena = cra(C_WU0 + o.layer);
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
                get_noc_addr_from_bank_id<true>(bank, warena + off + slot * W_PAGE_BYTES),
                s0 + (issued & 7u) * W_PAGE_BYTES, W_PAGE_BYTES);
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

// W_ATTN NCRISC: Q and K|V are ALREADY 100% in L1! Push CB_Q/CB_KV -> participate in Dual-NoC CTX_U ring!
C3_HOT void attn_read(const Core& c, const Lay& L, uint32_t A, uint32_t& rtag) {
    if (c.x < H_KV) {
        cb_point(CB_Q, A + L.q, GQA * HD_T, T16);
        cb_point(CB_KV, A + L.kv, 2 * PT * HD_T, T16);
        cb_push_back(CB_Q, GQA * HD_T);
        cb_push_back(CB_KV, 2 * PT * HD_T);
    }
    ring_pos_x(3, c, A + L1_IN0_D, rtag);
}

// W_EMBED on PT * NCOL cores: each core (x, y) loads & tilizes its n_own = 10/12/14 tiles + fused L0 RMSNorm ring!
C3_OS void embed_read(const Core& c, const Lay& L, uint32_t A, uint32_t& rtag) {
    const uint32_t n_own = 2 * split_we_n(D_T / 2, c.x);  // 10, 12, or 14 tiles
    const uint32_t c0 = 2 * split_we_0(D_T / 2, c.x);
    const uint32_t row_bytes = n_own * 64u;               // 640, 768, or 896 B (all 128B aligned!)
    const uint32_t byte_off = c0 * 64u;

    cb_point(CB_S16, A + L.s16, n_own, T16);
    const uint32_t ids = A + L.tok;
    const uint32_t rm = A + L.rm;
    rdp(C_TOK, P_TOK * 4, 0, ids);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const auto emb = dram(C_EMB, 4096 * 2);
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids);
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t pos = c.y * 32 + i;
        const uint32_t tk = (pos < P_TOK) ? tok[pos] : 0u;
        noc_async_read(emb.get_noc_addr(tk, byte_off), rm + i * row_bytes, row_bytes);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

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

    fused_rms_ncrisc(c, L, A, rtag);
}

C3_OS void push_opd(const Op& o, const Lay& L, const Core& c, uint32_t A) {
    cb_reserve_back(CB_OPD, 1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OPD));
    for (uint32_t i = 0; i < OD_N; ++i) {
        d[i] = 0;
    }
    uint32_t kind = K_NOP;
    if (o.kind == K_MM) {
        kind = (c.y < PT && mm_pairs(o, c.x) > 0) ? K_MM : K_NOP;
    } else if (o.kind == K_EMBED) {
        kind = (c.y < PT) ? K_EMBED : K_NOP;
    } else if (o.kind == K_ATTN) {
        kind = (c.y < PT && c.x < H_KV) ? K_ATTN : K_NOP;
    }
    d[OD_KIND] = kind;
    d[OD_WHAT] = o.what;
    d[OD_LAYER] = o.layer;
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
    if (o.what == W_DOWN && o.layer == N_LAYERS - 2) flags |= 4u;  // pop XRES_A on layer 34!
    if (o.what == W_QKV && o.layer == N_LAYERS - 1) flags |= 8u;   // layer 35 QKV!
    d[OD_FLAGS] = flags;
    const uint32_t off[OA_N] = {L.in0, L.w, L.s16, L.s32, L.o8, L.o16, L.scr, L.r,
                                L.d,   L.q, L.kv,  L.ss,  L.p,  L.m,   L.op_};
    for (uint32_t i = 0; i < OA_N; ++i) {
        d[OD_A + i] = A + off[i];
    }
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
    if (c.y < PT) {
        cb_reserve_back(CB_ROPE, 2 * HD_T);
        const uint32_t ar = get_write_ptr(CB_ROPE);
        for (uint32_t d = 0; d < HD_T; ++d) {
            rdp(C_COS_P, T16, c.y * HD_T + d, ar + d * T16);
            rdp(C_SIN_P, T16, c.y * HD_T + d, ar + (HD_T + d) * T16);
        }
        if (c.x < H_KV) {
            cb_reserve_back(CB_MASK_P, PT);
            const uint32_t am = get_write_ptr(CB_MASK_P);
            for (uint32_t t = 0; t < PT; ++t) {
                rdp(C_MASK, T16, c.y * PT + t, am + t * T16);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, CST_N);
    if (c.y < PT) {
        cb_push_back(CB_ROPE, 2 * HD_T);
        if (c.x < H_KV) {
            cb_push_back(CB_MASK_P, PT);
        }
    }

    const uint32_t A = cbase(CB_ARENA);
    uint32_t wf_base = 0;
    uint32_t pre_issued = 0;
    uint32_t rtag = 0;
    auto find_next_mm = [&](uint32_t cur_op, Op& nxt) -> bool {
        for (uint32_t nop = cur_op + 1; nop < N_OPS; ++nop) {
            Op cand = describe(nop);
            if (cand.kind == K_MM) {
                nxt = cand;
                return true;
            }
        }
        return false;
    };

    for (uint32_t op = 0; op < N_OPS; ++op) {
        const Op o = describe(op);
        const Lay L = layout(o);
        share_oplay(o, L, op);
        push_opd(o, L, c, A);
        switch (o.kind) {
            case K_MM:
                if (c.y < PT) {
                    mm_receive(o, c, L, A, op, rtag);
                } else if (c.y == WF_Y) {
                    feed_w_read(o, c, L, A, wf_base, pre_issued);
                    pre_issued = 0;
                    wait_ge(S_WF_CONS, wf_base);
                    Op nxt;
                    if (find_next_mm(op, nxt)) {
                        pre_issued = prefetch_w_issue(nxt, c, A);
                    }
                }
                break;
            case K_ATTN:
                if (c.y < PT) {
                    attn_read(c, L, A, rtag);
                }
                break;
            case K_EMBED:
                if (c.y < PT) {
                    embed_read(c, L, A, rtag);
                } else if (c.y == WF_Y && pre_issued == 0) {
                    Op nxt;
                    if (find_next_mm(op, nxt)) {
                        pre_issued = prefetch_w_issue(nxt, c, A);
                    }
                }
                break;
            default: break;
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        *s_ptr(S_NCDONE) = op + 1;
        wait_ge(S_GO, op + 1);
    }
    noc_async_full_barrier();
}
