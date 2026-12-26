// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (NAT_DECODE) BRISC (NoC 1):
//   - Zero-barrier 1-column-per-bank 64-core producer-consumer dataflow
//   - Overlapped exact unfolded RMSNorm (Owners send x_g + x_sq -> H0 mcasts x_g immediately + overlaps r!)
//   - 100% in-L1 ShortConv conv_state[10][2] update (ZERO DRAM writes!)
//   - 100% in-L1 decode KV cache[6][2] update (ZERO DRAM writes, ZERO cross-core attn merge!)
//   - On-device 25,600-vocab greedy argmax across 64 cores -> H0 reduces & broadcasts next NAT token!
#include "nd_dm.hpp"

using namespace nd;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<DT_ACC>();
FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }

// Write 32 bf16 elements (64 B at src_rm) into row 0 of a zeroed bf16 tile at dst_tile.
NAT_OS void fill_row0_tile(uint32_t dst_tile, uint32_t src_rm) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    for (uint32_t i = 0; i < T16 / 4; ++i) {
        d[i] = 0;
    }
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_rm);
    for (uint32_t i = 0; i < 8; ++i) {
        d[i] = s[i];            // face 0 row 0 (cols 0..15)
        d[128 + i] = s[8 + i];  // face 1 row 0 (cols 16..31)
    }
    asm volatile("fence" ::: "memory");
}

// Copy row 0 of src_tile into row `dst_row` (0..31) of dst_tile (for in-L1 decode KV append!)
NAT_OS void append_row0_to_row(uint32_t dst_tile, uint32_t src_tile, uint32_t dst_row) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_tile);
    const uint32_t db = (dst_row >> 4) * 256u + (dst_row & 15u) * 8u;
    for (uint32_t w = 0; w < 8; ++w) {
        d[db + w] = s[w];
        d[db + 128 + w] = s[128 + w];
    }
    asm volatile("fence" ::: "memory");
}

// Copy full bf16 tile in L1
NAT_OS void copy_l1_tile(uint32_t dst, uint32_t src) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t i = 0; i < T16 / 4; ++i) {
        d[i] = s[i];
    }
    asm volatile("fence" ::: "memory");
}

NAT_OS void zero_l1_bytes(uint32_t dst, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        d[i] = 0;
    }
    asm volatile("fence" ::: "memory");
}

NAT_OS void boot(const DCore& c) {
    for (uint32_t w = 0; w < DS_WORDS; ++w) {
        *ds_ptr(w) = 0;
    }
    const uint32_t h0x = cra(DC_H0_X), h0y = cra(DC_H0_Y);
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(h0x, h0y, sem_arr), 1);
    if (c.has(DR_H0)) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        noc_async_read_page(0, bdram(DC_CTRL, 64), ds_addr(DS_CTRL));
        noc_async_read_barrier();
        invalidate_l1_cache();
        noc_async_write_multicast(
            ds_addr(DS_CTRL),
            mcast_addr(cra(DC_ALL_X0), cra(DC_ALL_Y0), cra(DC_ALL_X1), cra(DC_ALL_Y1), ds_addr(DS_CTRL)),
            64,
            NCORES - 1,
            false);
        noc_async_write_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(
            sem_go,
            mcast_addr(cra(DC_ALL_X0), cra(DC_ALL_Y0), cra(DC_ALL_X1), cra(DC_ALL_Y1), sem_go),
            NCORES - 1);
        noc_async_writes_flushed();
    }
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    if (c.has(DR_MAIN | DR_H0)) {
        cb_reserve_back(CB_SYNC, 1);
        cb_push_back(CB_SYNC, 1);
    }
}

// ------------------------------------------------------------------ H0 Hub
NAT_OS void h0_broadcast_tok(uint32_t tok_id, uint32_t done, uint32_t& tok_seq) {
    ++tok_seq;
    volatile tt_l1_ptr uint32_t* msg = ds_ptr(DS_TOK_MSG);
    msg[0] = tok_id;
    msg[1] = done;
    msg[2] = tok_seq;
    msg[3] = 0u;
    asm volatile("fence" ::: "memory");
    dmcast_flag(
        cra(DC_ALL_X0), cra(DC_ALL_Y0), cra(DC_ALL_X1), cra(DC_ALL_Y1), NCORES - 1u,
        ds_addr(DS_TOK_MSG), ds_addr(DS_TOK_MSG), 16, DS_SRC0 + 7, DS_TOK_FLG, tok_seq);
    noc_async_write_barrier();
    *ds_ptr(DS_TOK_FLG) = tok_seq;
}

NAT_OS uint32_t h0_run_lm_head(uint32_t& lm_rdy, uint32_t& lm_flg, uint32_t& lm_arr) {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t mwx0 = cra(DC_MW_X0), mwy0 = cra(DC_MW_Y0), mwx1 = cra(DC_MW_X1), mwy1 = cra(DC_MW_Y1);
    const uint32_t mex0 = cra(DC_ME_X0), mey0 = cra(DC_ME_Y0), mex1 = cra(DC_ME_X1), mey1 = cra(DC_ME_Y1);

    lm_rdy += 64u;
    dwait_ge(DS_LM_RDY, lm_rdy);
    ++lm_flg;
    dmcast_flag(mwx0, mwy0, mwx1, mwy1, 32, in0, in0, D_T * T16, DS_SRC0 + 0, DS_LM_FLAG, lm_flg);
    dmcast_flag(mex0, mey0, mex1, mey1, 32, in0, in0, D_T * T16, DS_SRC0 + 1, DS_LM_FLAG, lm_flg);
    noc_async_write_barrier();

    lm_arr += 64u;
    dwait_ge(DS_LM_ARR, lm_arr);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    volatile tt_l1_ptr uint32_t* tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + DS_ARGMAX_OFF);
    int32_t best_ord = static_cast<int32_t>(tab[0]);
    uint32_t best_idx = tab[1];
    for (uint32_t m = 1u; m < 64u; ++m) {
        const int32_t v = static_cast<int32_t>(tab[m * 4u + 0u]);
        if (v > best_ord) {
            best_ord = v;
            best_idx = tab[m * 4u + 1u];
        }
    }
    return best_idx;
}

// H0 phase: wait for 32 Owners' (x_g + x_sq) -> mcast x_g to target rect -> overlap TRISC r -> mcast r!
NAT_OS void h0_rms_mcast(
    bool to_all_mains,
    uint32_t& xg_arr,
    uint32_t& rdy_cnt,
    uint32_t& flg_cnt,
    uint32_t& r_cnt) {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t rout = cbase(CB_ROUT);
    const uint32_t wx0 = cra(to_all_mains ? DC_MW_X0 : DC_OW_X0);
    const uint32_t wy0 = cra(to_all_mains ? DC_MW_Y0 : DC_OW_Y0);
    const uint32_t wx1 = cra(to_all_mains ? DC_MW_X1 : DC_OW_X1);
    const uint32_t wy1 = cra(to_all_mains ? DC_MW_Y1 : DC_OW_Y1);
    const uint32_t ex0 = cra(to_all_mains ? DC_ME_X0 : DC_OE_X0);
    const uint32_t ey0 = cra(to_all_mains ? DC_ME_Y0 : DC_OE_Y0);
    const uint32_t ex1 = cra(to_all_mains ? DC_ME_X1 : DC_OE_X1);
    const uint32_t ey1 = cra(to_all_mains ? DC_ME_Y1 : DC_OE_Y1);
    const uint32_t ndst = to_all_mains ? 32u : 16u;
    const uint32_t w_rdy = to_all_mains ? DS_XM_RDY : DS_XG_RDY;
    const uint32_t w_flg = to_all_mains ? DS_XM_FLAG : DS_XG_FLAG;
    const uint32_t w_rflg = to_all_mains ? DS_RM_FLAG : DS_R_FLAG;

    cb_reserve_back(CB_H0_SQ, D_T);
    xg_arr += D_T;
    dwait_ge(DS_XG_ARR, xg_arr);
    // Kick off TRISC r calculation immediately while we multicast x_g!
    cb_push_back(CB_H0_SQ, D_T);

    rdy_cnt += 2u * ndst;
    dwait_ge(w_rdy, rdy_cnt);
    ++flg_cnt;
    dmcast_flag(wx0, wy0, wx1, wy1, ndst, in0, in0, D_T * T16, DS_SRC0 + 0, w_flg, flg_cnt);
    dmcast_flag(ex0, ey0, ex1, ey1, ndst, in0, in0, D_T * T16, DS_SRC0 + 1, w_flg, flg_cnt);
    noc_async_write_barrier();

    // Wait for H0 TRISC r output in CB_H0_R -> mcast r to consumers' CB_ROUT!
    cb_wait_front(CB_H0_R, 1);
    const uint32_t r_src = get_read_ptr(CB_H0_R);
    ++r_cnt;
    dmcast_flag(wx0, wy0, wx1, wy1, ndst, r_src, rout, T16, DS_SRC0 + 2, w_rflg, r_cnt);
    dmcast_flag(ex0, ey0, ex1, ey1, ndst, r_src, rout, T16, DS_SRC0 + 3, w_rflg, r_cnt);
    noc_async_write_barrier();
    cb_pop_front(CB_H0_R, 1);
}

NAT_OS void run_h0(uint32_t max_steps) {
    const uint32_t n_decode = (max_steps > 0u) ? (max_steps - 1u) : 0u;
    volatile tt_l1_ptr uint32_t* out_tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + DS_OUT_TOK_OFF);
    for (uint32_t i = 0; i < OUT_TOK_WORDS; ++i) {
        out_tok[i] = 0u;
    }
    out_tok[1] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    out_tok[2] = out_tok[1];

    uint32_t n_gen = 0u;
    uint32_t xg_arr = 0u, xg_rdy = 0u, xg_flg = 0u, r_flg = 0u;
    uint32_t xm_rdy = 0u, xm_flg = 0u, rm_flg = 0u;
    uint32_t lm_rdy = 0u, lm_flg = 0u, lm_arr = 0u, tok_seq = 0u;

    // Step 0: Read PREFIX OUT_HIDDEN [32 tiles] directly from DRAM into CB_IN0 -> run lm_head -> tok_0!
    if (max_steps > 0u) {
        const auto oh_acc = bdram(DC_OUT_HIDDEN, T16);
        const uint32_t in0 = cbase(CB_IN0);
        for (uint32_t t = 0; t < D_T; ++t) {
            noc_async_read_page(t, oh_acc, in0 + t * T16);
        }
        noc_async_read_barrier();
        const uint32_t tok0 = h0_run_lm_head(lm_rdy, lm_flg, lm_arr);
        out_tok[4u + n_gen] = tok0;
        ++n_gen;
        out_tok[2] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        h0_broadcast_tok(tok0, (n_gen >= max_steps) ? 1u : 0u, tok_seq);
    }

    // Steps 1 .. max_steps - 1
    for (uint32_t s = 0u; s < n_decode; ++s) {
        for (uint32_t l = 0u; l < N_LAYERS; ++l) {
            // Operator RMSNorm -> mcast x_g & r to 32 Owners (y=0..3)
            h0_rms_mcast(false, xg_arr, xg_rdy, xg_flg, r_flg);
            // FFN RMSNorm -> mcast x_mid_g & r_2 to ALL 64 Main cores (y=0..7)
            h0_rms_mcast(true, xg_arr, xm_rdy, xm_flg, rm_flg);
        }
        // Final embedding_norm -> mcast x_g & r to ALL 64 Main cores -> lm_head!
        // Note: h0_rms_mcast puts x_g in CB_IN0 and r in CB_ROUT on all 64 mains;
        // reuse DS_LM_ARR for argmax reduction directly!
        const uint32_t in0 = cbase(CB_IN0);
        const uint32_t rout = cbase(CB_ROUT);
        const uint32_t mwx0 = cra(DC_MW_X0), mwy0 = cra(DC_MW_Y0), mwx1 = cra(DC_MW_X1), mwy1 = cra(DC_MW_Y1);
        const uint32_t mex0 = cra(DC_ME_X0), mey0 = cra(DC_ME_Y0), mex1 = cra(DC_ME_X1), mey1 = cra(DC_ME_Y1);
        cb_reserve_back(CB_H0_SQ, D_T);
        xg_arr += D_T;
        dwait_ge(DS_XG_ARR, xg_arr);
        cb_push_back(CB_H0_SQ, D_T);

        lm_rdy += 64u;
        dwait_ge(DS_LM_RDY, lm_rdy);
        ++lm_flg;
        dmcast_flag(mwx0, mwy0, mwx1, mwy1, 32, in0, in0, D_T * T16, DS_SRC0 + 0, DS_LM_FLAG, lm_flg);
        dmcast_flag(mex0, mey0, mex1, mey1, 32, in0, in0, D_T * T16, DS_SRC0 + 1, DS_LM_FLAG, lm_flg);
        noc_async_write_barrier();

        // Drain H0 TRISC's final r (not even needed for argmax since r > 0, keeps CB_H0_R empty!)
        cb_wait_front(CB_H0_R, 1);
        cb_pop_front(CB_H0_R, 1);

        lm_arr += 64u;
        dwait_ge(DS_LM_ARR, lm_arr);
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        volatile tt_l1_ptr uint32_t* tab =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + DS_ARGMAX_OFF);
        int32_t best_ord = static_cast<int32_t>(tab[0]);
        uint32_t best_idx = tab[1];
        for (uint32_t m = 1u; m < 64u; ++m) {
            const int32_t v = static_cast<int32_t>(tab[m * 4u + 0u]);
            if (v > best_ord) {
                best_ord = v;
                best_idx = tab[m * 4u + 1u];
            }
        }
        out_tok[4u + n_gen] = best_idx;
        ++n_gen;
        const uint32_t done = (n_gen >= max_steps) ? 1u : 0u;
        h0_broadcast_tok(best_idx, done, tok_seq);
    }

    out_tok[0] = n_gen;
    out_tok[3] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    asm volatile("fence" ::: "memory");
    noc_async_write_page(0, bdram(DC_OUT_TOKENS, OUT_TOK_WORDS * 4u), cbase(CB_SYNC) + DS_OUT_TOK_OFF);
    noc_async_write_barrier();
}

// ------------------------------------------------------------------ H1 Hub (op output mcast -> 64 mains for out_proj)
NAT_OS void run_h1(uint32_t max_steps) {
    const uint32_t n_decode = (max_steps > 0u) ? (max_steps - 1u) : 0u;
    if (n_decode == 0u) {
        return;
    }
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t mwx0 = cra(DC_MW_X0), mwy0 = cra(DC_MW_Y0), mwx1 = cra(DC_MW_X1), mwy1 = cra(DC_MW_Y1);
    const uint32_t mex0 = cra(DC_ME_X0), mey0 = cra(DC_ME_Y0), mex1 = cra(DC_ME_X1), mey1 = cra(DC_ME_Y1);

    uint32_t op_arr = 0u, op_rdy = 0u, op_flg = 0u;
    for (uint32_t s = 0u; s < n_decode; ++s) {
        for (uint32_t l = 0u; l < N_LAYERS; ++l) {
            op_arr += D_T;
            dwait_ge(DS_OP_ARR, op_arr);
            op_rdy += 64u;
            dwait_ge(DS_OP_RDY, op_rdy);
            ++op_flg;
            dmcast_flag(mwx0, mwy0, mwx1, mwy1, 32, in0, in0, D_T * T16, DS_SRC0 + 0, DS_OP_FLAG, op_flg);
            dmcast_flag(mex0, mey0, mex1, mey1, 32, in0, in0, D_T * T16, DS_SRC0 + 1, DS_OP_FLAG, op_flg);
            noc_async_write_barrier();
        }
    }
}

// ------------------------------------------------------------------ Main core (64 cores) lm_head argmax helper
NAT_OS void main_run_lm_head(const DCore& c, uint32_t h0x, uint32_t h0y, uint32_t& lm_flg) {
    cb_reserve_back(CB_IN0, D_T);
    dinc(h0x, h0y, DS_LM_RDY);
    ++lm_flg;
    dwait_ge(DS_LM_FLAG, lm_flg);
    cb_push_back(CB_IN0, D_T);

    int32_t best_ord = static_cast<int32_t>(0x80000000u);
    uint32_t best_idx = 0u;
    for (uint32_t t = 0u; t < c.lm_tiles; ++t) {
        cb_wait_front(CB_O32, 1);
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_O32));
        const uint32_t col_base = (c.lm_tile0 + t) * 32u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const int32_t v = f32_ordered(p[j]);
            if (v > best_ord) {
                best_ord = v;
                best_idx = col_base + j;
            }
        }
        for (uint32_t j = 0u; j < 16u; ++j) {
            const int32_t v = f32_ordered(p[256u + j]);
            if (v > best_ord) {
                best_ord = v;
                best_idx = col_base + 16u + j;
            }
        }
        cb_pop_front(CB_O32, 1);
    }
    const uint32_t main_idx = c.ci * 8u + c.y;
    volatile tt_l1_ptr uint32_t* loc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + DS_ARGMAX_OFF);
    loc[0] = static_cast<uint32_t>(best_ord);
    loc[1] = best_idx;
    asm volatile("fence" ::: "memory");
    noc_async_write(
        cbase(CB_SYNC) + DS_ARGMAX_OFF,
        get_noc_addr(h0x, h0y, cbase(CB_SYNC) + DS_ARGMAX_OFF + main_idx * 16u),
        16);
    noc_async_write_barrier();
    dinc(h0x, h0y, DS_LM_ARR);
}

// ------------------------------------------------------------------ Owner helper: send (x_g, x_sq) -> H0
NAT_OS void owner_send_xg(const DCore& c, uint32_t h0x, uint32_t h0y) {
    cb_wait_front(CB_O16, 1);
    cb_wait_front(CB_O32, 1);
    const uint32_t xg_src = get_read_ptr(CB_O16);
    const uint32_t sq_src = get_read_ptr(CB_O32);
    noc_async_write(xg_src, get_noc_addr(h0x, h0y, cbase(CB_IN0) + c.owner_m * T16), T16);
    noc_async_write(sq_src, get_noc_addr(h0x, h0y, cbase(CB_H0_SQ) + c.owner_m * T32), T32);
    noc_async_write_barrier();
    dinc(h0x, h0y, DS_XG_ARR);
    cb_pop_front(CB_O16, 1);
    cb_pop_front(CB_O32, 1);
}

// ------------------------------------------------------------------ Main cores (64 cores)
NAT_OS void run_main(const DCore& c, uint32_t valid_len, uint32_t pt, uint32_t max_steps) {
    const uint32_t n_decode = (max_steps > 0u) ? (max_steps - 1u) : 0u;
    const uint32_t h0x = cra(DC_H0_X), h0y = cra(DC_H0_Y);
    const uint32_t h1x = cra(DC_H1_X), h1y = cra(DC_H1_Y);

    uint32_t xg_flg = 0u, r_flg = 0u, xm_flg = 0u, rm_flg = 0u, op_flg = 0u, o_arr = 0u;
    uint32_t dk_rdy = 0u, dv_rdy = 0u, dk_flg = 0u, dv_flg = 0u;
    uint32_t h_arr = 0u, h_rdy = 0u, h_flg = 0u, red_arr = 0u;
    uint32_t lm_flg = 0u, tok_seq = 0u;

    // Load resident per-role tables ONCE at boot (before Step 0!)
    if (n_decode > 0u) {
        if (c.has(DR_OWNER)) {
            // 1. Resident 33 norm gamma tiles in CB_GAMMA
            const auto nw = bdram(DC_NORMW, T16);
            cb_reserve_back(CB_GAMMA, 33);
            const uint32_t ga = get_write_ptr(CB_GAMMA);
            for (uint32_t i = 0; i < 33; ++i) {
                noc_async_read_page(i * D_T + c.owner_m, nw, ga + i * T16);
            }
            // 2. Resident 10 conv_w tiles in CB_CW
            const auto cw = bdram(DC_CONVW, T16);
            cb_reserve_back(CB_CW, N_CONV);
            const uint32_t ca = get_write_ptr(CB_CW);
            for (uint32_t i = 0; i < N_CONV; ++i) {
                noc_async_read_page(i * D_T + c.owner_m, cw, ca + i * T16);
            }
            // 3. Reload 10 x 2 conv_state tiles from NAT_PREFIX into BRISC-private CB_STATE!
            const auto cs = bdram(DC_CONV_STATE, T16);
            const uint32_t csa = cbase(CB_STATE);
            for (uint32_t i = 0; i < N_CONV; ++i) {
                noc_async_read_page(i * 64u + c.owner_m * 2u + 0u, cs, csa + (i * 2u + 0u) * T16);
                noc_async_read_page(i * 64u + c.owner_m * 2u + 1u, cs, csa + (i * 2u + 1u) * T16);
            }
            // 4. QK-norm weights on y = 0, 1, 2
            if (c.has(DR_Q0 | DR_Q1 | DR_KV_K)) {
                const auto qkn = bdram(DC_QKNORM, T16);
                const uint32_t qoff = c.has(DR_KV_K) ? 2u : 0u;
                cb_reserve_back(CB_QKN, N_FULL * DH_T);
                const uint32_t qa = get_write_ptr(CB_QKN);
                for (uint32_t a = 0; a < N_FULL; ++a) {
                    noc_async_read_page(a * 4u + qoff + 0u, qkn, qa + (a * DH_T + 0u) * T16);
                    noc_async_read_page(a * 4u + qoff + 1u, qkn, qa + (a * DH_T + 1u) * T16);
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_GAMMA, 33);
            cb_push_back(CB_CW, N_CONV);
            if (c.has(DR_Q0 | DR_Q1 | DR_KV_K)) {
                cb_push_back(CB_QKN, N_FULL * DH_T);
            }
            // 5. Zero in-L1 decode KV buffer on y = 2, 3 (placed at CB_STATE + 20*T16? Wait:
            //    y=2,3 ALSO have conv_state in CB_STATE[0..19]! Wait: CB_STATE is 20 tiles,
            //    so use CB_PRE_KV (48 tiles, UNUSED by y=2,3!!) for dec_kv[6][2] (12 tiles)!)
            if (c.has(DR_KV_K | DR_KV_V)) {
                zero_l1_bytes(cbase(CB_PRE_KV), N_FULL * DH_T * T16);
            }
        }
    }

    // Step 0: initial lm_head -> tok_0
    uint32_t cur_tok = 0u;
    if (max_steps > 0u) {
        main_run_lm_head(c, h0x, h0y, lm_flg);
        ++tok_seq;
        dwait_ge(DS_TOK_FLG, tok_seq);
        cur_tok = ds_ptr(DS_TOK_MSG)[0];
        if (ds_ptr(DS_TOK_MSG)[1] != 0u) {
            return;
        }
    }

    const uint32_t mp = mlp_pairs_for_y(c.y);
    const uint32_t row_h = row_h_tiles_for_y(c.y);
    const auto emb_acc = bdram(DC_ACT_EMB, 1024 * 2);
    const auto rope_acc = bdram(DC_ROPE, 128 * 2);
    const auto vmask_acc = bdram(DC_VMASK, T16);
    const auto cmask_acc = bdram(DC_CMASK, T16);

    for (uint32_t s = 0u; s < n_decode; ++s) {
        const uint32_t pos = valid_len + s;

        // 1. Load per-step RoPE on y = 0, 1, 2 (once per step, reused across all 6 attn layers!)
        if (c.has(DR_Q0 | DR_Q1 | DR_KV_K)) {
            const uint32_t r_rm = cbase(CB_SYNC) + DS_ROPE_OFF;
            noc_async_read_page(pos, rope_acc, r_rm);
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_reserve_back(CB_ROPE, 4);
            const uint32_t rp = get_write_ptr(CB_ROPE);
            fill_row0_tile(rp + 0 * T16, r_rm + 0);    // cos0
            fill_row0_tile(rp + 1 * T16, r_rm + 64);   // cos1
            fill_row0_tile(rp + 2 * T16, r_rm + 128);  // sin0 (-sin)
            fill_row0_tile(rp + 3 * T16, r_rm + 192);  // sin1 (+sin)
            cb_push_back(CB_ROPE, 4);
        }

        // 2. Load per-step attention masks on y = 0, 1 (vmask only on s==0; only 1 cmask tile per step!)
        if (c.has(DR_Q0 | DR_Q1)) {
            cb_reserve_back(CB_MSK, MAX_PT + 1u);
            const uint32_t mp_dst = get_write_ptr(CB_MSK);
            if (s == 0u) {
                for (uint32_t t = 0; t < pt; ++t) {
                    noc_async_read_page(t, vmask_acc, mp_dst + t * T16);
                }
            }
            noc_async_read_page(s, cmask_acc, mp_dst + pt * T16);
            noc_async_read_barrier();
            cb_push_back(CB_MSK, MAX_PT + 1u);
        }

        // 3. Owners load 64B slice of action_embed[cur_tok] -> CB_EMB -> send initial (x_g, x_sq) to H0!
        if (c.has(DR_OWNER)) {
            const uint32_t e_rm = cbase(CB_SYNC) + DS_EMB_OFF;
            noc_async_read(emb_acc.get_noc_addr(cur_tok, c.owner_m * 64u), e_rm, 64);
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_reserve_back(CB_EMB, 1);
            fill_row0_tile(get_write_ptr(CB_EMB), e_rm);
            cb_push_back(CB_EMB, 1);
            owner_send_xg(c, h0x, h0y);
        }

        uint32_t cidx = 0u, aidx = 0u;
        for (uint32_t l = 0u; l < N_LAYERS; ++l) {
            const bool full = is_full_layer(l);

            // ---------------- Phase A: Operator (ShortConv or FullAttention) on y = 0..3
            if (c.has(DR_OWNER)) {
                // Receive x_g + overlapped r from H0
                cb_reserve_back(CB_IN0, D_T);
                dinc(h0x, h0y, DS_XG_RDY);
                ++xg_flg;
                dwait_ge(DS_XG_FLAG, xg_flg);
                cb_push_back(CB_IN0, D_T);

                if (!full) {
                    // Push current conv_state [s0, s1] from BRISC-private CB_STATE into CB_CS_IN!
                    const uint32_t cs_base = cbase(CB_STATE) + cidx * 2u * T16;
                    cb_reserve_back(CB_CS_IN, 2);
                    const uint32_t csi = get_write_ptr(CB_CS_IN);
                    copy_l1_tile(csi + 0 * T16, cs_base + 0 * T16);
                    copy_l1_tile(csi + 1 * T16, cs_base + 1 * T16);
                    cb_push_back(CB_CS_IN, 2);
                } else if (c.has(DR_Q0 | DR_Q1)) {
                    // Overlap prefix K & V DRAM prefetch behind H0 RMSNorm + w_qkv matmul!
                    constexpr uint32_t FULL_KV_T = 2u * MAX_PT * DH_T;
                    cb_reserve_back(CB_PRE_KV, FULL_KV_T);
                    const uint32_t pkv = get_write_ptr(CB_PRE_KV);
                    const auto kc = bdram(DC_PRE_K + aidx, T16);
                    const auto vc = bdram(DC_PRE_V + aidx, T16);
                    for (uint32_t t = 0; t < pt; ++t) {
                        for (uint32_t d = 0; d < DH_T; ++d) {
                            noc_async_read_page(t * 16u + c.ci * DH_T + d, kc, pkv + (t * DH_T + d) * T16);
                            noc_async_read_page(t * 16u + c.ci * DH_T + d, vc, pkv + ((pt + t) * DH_T + d) * T16);
                        }
                    }
                }

                // Wait for overlapped scalar r from H0 -> push CB_ROUT
                cb_reserve_back(CB_ROUT, 1);
                ++r_flg;
                dwait_ge(DS_R_FLAG, r_flg);
                cb_push_back(CB_ROUT, 1);

                if (!full) {
                    // Receive new bx in CB_CS_OUT -> shift conv_state in-L1: s0 = s1, s1 = bx!
                    cb_wait_front(CB_CS_OUT, 1);
                    invalidate_l1_cache();
                    const uint32_t cs_base = cbase(CB_STATE) + cidx * 2u * T16;
                    copy_l1_tile(cs_base + 0 * T16, cs_base + 1 * T16);
                    copy_l1_tile(cs_base + 1 * T16, get_read_ptr(CB_CS_OUT));
                    cb_pop_front(CB_CS_OUT, 1);

                    // Send y_conv[owner_m] (1 tile) -> H1
                    cb_wait_front(CB_O16, 1);
                    noc_async_write(get_read_ptr(CB_O16), get_noc_addr(h1x, h1y, cbase(CB_IN0) + c.owner_m * T16), T16);
                    noc_async_write_barrier();
                    dinc(h1x, h1y, DS_OP_ARR);
                    cb_pop_front(CB_O16, 1);
                    ++cidx;
                } else {
                    // FullAttention layer aidx!
                    if (c.has(DR_Q0 | DR_Q1)) {
                        // Land prefetched prefix K & V (issued above while w_qkv ran!)
                        constexpr uint32_t FULL_KV_T = 2u * MAX_PT * DH_T;
                        noc_async_read_barrier();
                        cb_push_back(CB_PRE_KV, FULL_KV_T);

                        // Receive updated decode K & V from y=2 and y=3 into CB_DEC_KV[0..3]!
                        cb_reserve_back(CB_DEC_KV, 2 * DH_T);
                        dinc(c.nocx, c.nocy_col[2], DS_DK_RDY);
                        dinc(c.nocx, c.nocy_col[3], DS_DV_RDY);
                        ++dk_flg;
                        ++dv_flg;
                        dwait_ge(DS_DK_FLAG, dk_flg);
                        dwait_ge(DS_DV_FLAG, dv_flg);
                        cb_push_back(CB_DEC_KV, 2 * DH_T);

                        // Wait for FlashAttn output (2 tiles, 1-by-1 wrap-safe!) -> send to H1!
                        const uint32_t qh = 2u * c.ci + (c.has(DR_Q1) ? 1u : 0u);
                        for (uint32_t d = 0; d < DH_T; ++d) {
                            cb_wait_front(CB_O16, 1);
                            noc_async_write(
                                get_read_ptr(CB_O16), get_noc_addr(h1x, h1y, cbase(CB_IN0) + (qh * DH_T + d) * T16), T16);
                            noc_async_writes_flushed();
                            cb_pop_front(CB_O16, 1);
                        }
                        noc_async_write_barrier();
                        dinc(h1x, h1y, DS_OP_ARR, DH_T);
                    } else if (c.has(DR_KV_K)) {
                        // Append new K row 0 -> row s of in-L1 dec_k[aidx] (in CB_PRE_KV!), send to y=0 & y=1!
                        const uint32_t dkv_base = cbase(CB_PRE_KV) + aidx * DH_T * T16;
                        for (uint32_t d = 0; d < DH_T; ++d) {
                            cb_wait_front(CB_O16, 1);
                            invalidate_l1_cache();
                            append_row0_to_row(dkv_base + d * T16, get_read_ptr(CB_O16), s);
                            cb_pop_front(CB_O16, 1);
                        }
                        dk_rdy += 2u;
                        dwait_ge(DS_DK_RDY, dk_rdy);
                        const uint32_t dst_k = cbase(CB_DEC_KV);
                        noc_async_write(dkv_base, get_noc_addr(c.nocx, c.nocy_col[0], dst_k), DH_T * T16);
                        noc_async_write(dkv_base, get_noc_addr(c.nocx, c.nocy_col[1], dst_k), DH_T * T16);
                        noc_async_write_barrier();
                        dinc(c.nocx, c.nocy_col[0], DS_DK_FLAG);
                        dinc(c.nocx, c.nocy_col[1], DS_DK_FLAG);
                    } else {  // DR_KV_V (y=3)
                        const uint32_t dkv_base = cbase(CB_PRE_KV) + aidx * DH_T * T16;
                        for (uint32_t d = 0; d < DH_T; ++d) {
                            cb_wait_front(CB_O16, 1);
                            invalidate_l1_cache();
                            append_row0_to_row(dkv_base + d * T16, get_read_ptr(CB_O16), s);
                            cb_pop_front(CB_O16, 1);
                        }
                        dv_rdy += 2u;
                        dwait_ge(DS_DV_RDY, dv_rdy);
                        const uint32_t dst_v = cbase(CB_DEC_KV) + DH_T * T16;
                        noc_async_write(dkv_base, get_noc_addr(c.nocx, c.nocy_col[0], dst_v), DH_T * T16);
                        noc_async_write(dkv_base, get_noc_addr(c.nocx, c.nocy_col[1], dst_v), DH_T * T16);
                        noc_async_write_barrier();
                        dinc(c.nocx, c.nocy_col[0], DS_DV_FLAG);
                        dinc(c.nocx, c.nocy_col[1], DS_DV_FLAG);
                    }
                    ++aidx;
                }
            }

            // ---------------- Phase B: out_proj (ALL 64 cores: y=0..3 K=0..15, y=4..7 K=16..31)
            cb_reserve_back(CB_IN0, D_T);
            dinc(h1x, h1y, DS_OP_RDY);
            ++op_flg;
            dwait_ge(DS_OP_FLAG, op_flg);
            cb_push_back(CB_IN0, D_T);

            if (c.has(DR_OWNER)) {
                // Receive 1 fp32 partial from (ci, y + 4) into CB_RED[0] (reserve/push all 8 so wr_ptr==cbase!)
                cb_reserve_back(CB_RED, 8);
                ++o_arr;
                dwait_ge(DS_O_ARR, o_arr);
                cb_push_back(CB_RED, 8);
                // Owner TRISC adds residual + partials -> x_mid, computes (x_mid_g, x_mid_sq) -> send to H0!
                owner_send_xg(c, h0x, h0y);
            } else {
                // y = 4..7 sends 1 fp32 out_proj partial directly up the column to (ci, y - 4)
                cb_wait_front(CB_O32, 1);
                noc_async_write(get_read_ptr(CB_O32), get_noc_addr(c.nocx, c.nocy_col[c.y - 4u], cbase(CB_RED)), T32);
                noc_async_write_barrier();
                dinc(c.nocx, c.nocy_col[c.y - 4u], DS_O_ARR);
                cb_pop_front(CB_O32, 1);
            }

            // ---------------- Phase C: SwiGLU MLP (w_gu -> row AllGather -> w_down -> column scatter!)
            // 1. Receive x_mid_g + overlapped r_2 from H0 on ALL 64 cores (dedicated FFN sync words!)
            cb_reserve_back(CB_IN0, D_T);
            dinc(h0x, h0y, DS_XM_RDY);
            ++xm_flg;
            dwait_ge(DS_XM_FLAG, xm_flg);
            cb_push_back(CB_IN0, D_T);

            cb_reserve_back(CB_ROUT, 1);
            ++rm_flg;
            dwait_ge(DS_RM_FLAG, rm_flg);
            cb_push_back(CB_ROUT, 1);

            // 2. Row AllGather of local h (pop 1 tile at a time from CB_O16 -> wrap-safe! push/pop full 24 on CB_HG!)
            const uint32_t hg_base = cbase(CB_HG);
            if (c.has(DR_ROWLEAD)) {
                cb_reserve_back(CB_HG, 24);
                for (uint32_t i = 0; i < mp; ++i) {
                    cb_wait_front(CB_O16, 1);
                    copy_l1_tile(hg_base + i * T16, get_read_ptr(CB_O16));
                    cb_pop_front(CB_O16, 1);
                }
                h_arr += 7u;
                dwait_ge(DS_H_ARR, h_arr);
                h_rdy += 7u;
                dwait_ge(DS_H_RDY, h_rdy);
                ++h_flg;
                const uint32_t rwx0 = cra(DC_RW_X0), rwx1 = cra(DC_RW_X1);
                const uint32_t rex0 = cra(DC_RE_X0), rex1 = cra(DC_RE_X1);
                dmcast_flag(rwx0, c.nocy, rwx1, c.nocy, 3, hg_base, hg_base, row_h * T16, DS_SRC0 + 4, DS_H_FLAG, h_flg);
                dmcast_flag(rex0, c.nocy, rex1, c.nocy, 4, hg_base, hg_base, row_h * T16, DS_SRC0 + 5, DS_H_FLAG, h_flg);
                noc_async_write_barrier();
                cb_push_back(CB_HG, 24);
            } else {
                cb_reserve_back(CB_HG, 24);
                for (uint32_t i = 0; i < mp; ++i) {
                    cb_wait_front(CB_O16, 1);
                    noc_async_write(
                        get_read_ptr(CB_O16), get_noc_addr(c.row0x, c.row0y, hg_base + (c.ci * mp + i) * T16), T16);
                    noc_async_writes_flushed();
                    cb_pop_front(CB_O16, 1);
                }
                noc_async_write_barrier();
                dinc(c.row0x, c.row0y, DS_H_ARR);
                dinc(c.row0x, c.row0y, DS_H_RDY);
                ++h_flg;
                dwait_ge(DS_H_FLAG, h_flg);
                cb_push_back(CB_HG, 24);
            }

            // 3. w_down: TRISC produces 4 fp32 partials 1-by-1 in CB_O32 -> scatter 1 tile to each Owner (ci, 0..3)!
            const uint32_t red_dst = cbase(CB_RED) + c.y * T32;
            for (uint32_t oy = 0; oy < 4; ++oy) {
                cb_wait_front(CB_O32, 1);
                const uint32_t src_dp = get_read_ptr(CB_O32);
                if (oy == c.y) {
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(red_dst);
                    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_dp);
                    for (uint32_t i = 0; i < T32 / 4; ++i) {
                        d[i] = sp[i];
                    }
                    asm volatile("fence" ::: "memory");
                } else {
                    noc_async_write(src_dp, get_noc_addr(c.nocx, c.nocy_col[oy], red_dst), T32);
                    noc_async_writes_flushed();
                }
                cb_pop_front(CB_O32, 1);
            }
            noc_async_write_barrier();
            for (uint32_t oy = 0; oy < 4; ++oy) {
                if (oy != c.y) {
                    dinc(c.nocx, c.nocy_col[oy], DS_RED_ARR);
                }
            }

            // 4. Owners wait for 7 peer Down partials -> TRISC reduces + residual -> computes next (x_g, x_sq) -> H0!
            if (c.has(DR_OWNER)) {
                cb_reserve_back(CB_RED, 8);
                red_arr += 7u;
                dwait_ge(DS_RED_ARR, red_arr);
                cb_push_back(CB_RED, 8);
                owner_send_xg(c, h0x, h0y);
            }
        }

        // 5. Final lm_head + greedy argmax -> next NAT token!
        main_run_lm_head(c, h0x, h0y, lm_flg);
        ++tok_seq;
        dwait_ge(DS_TOK_FLG, tok_seq);
        cur_tok = ds_ptr(DS_TOK_MSG)[0];
        if (ds_ptr(DS_TOK_MSG)[1] != 0u) {
            break;
        }
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    DCore c{};
    load_dcore(c);

    // Load constant tiles once into CB_CONST on cores with active TRISC (mains + H0)
    if (c.has(DR_MAIN | DR_H0)) {
        const auto cst = bdram(DC_CONST, T16);
        cb_reserve_back(CB_CONST, N_CONSTS);
        const uint32_t ca = get_write_ptr(CB_CONST);
        for (uint32_t i = 0; i < N_CONSTS; ++i) {
            noc_async_read_page(i, cst, ca + i * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_CONST, N_CONSTS);
    }

    boot(c);
    const uint32_t valid_len = ds_ptr(DS_CTRL)[0];
    const uint32_t pt = ds_ptr(DS_CTRL)[1];
    const uint32_t max_steps = ds_ptr(DS_CTRL)[2];

    if (c.has(DR_H0)) {
        run_h0(max_steps);
    } else if (c.has(DR_H1)) {
        run_h1(max_steps);
    } else if (c.has(DR_MAIN)) {
        run_main(c, valid_len, pt, max_steps);
    }
    noc_async_full_barrier();
}
