// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0_fast Stage 3 (FAST_DECODE) v3, BRISC (NoC 1):
//   - 1-Column-Per-DRAM-Bank 64-core topology (W rect: 0..3, E rect: east_x..east_x+3, y=0..7)
//   - Zero-barrier producer-consumer dataflow + overlapped RMSNorm + L1 pre_kv prefetch
//   - Full fp32 Down partials (same-column scatter!) + on-device 2,056-vocab greedy argmax & early EOS exit!
#include "dec_dm.hpp"

using namespace dec;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<DT_ACC>();
constexpr auto bacc_pre_kv = TensorAccessorArgs<bacc_dram.next_compile_time_args_offset()>();

FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }

// Write 32 bf16 elements (64 B at src_rm) into row 0 of a zeroed bf16 tile at dst_tile.
DEC_OS void fill_row0_tile(uint32_t dst_tile, uint32_t src_rm) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    for (uint32_t i = 0; i < T16 / 4; ++i) {
        d[i] = 0;
    }
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_rm);
    for (uint32_t i = 0; i < 8; ++i) {
        d[i] = s[i];            // face 0 row 0 (cols 0..15)
        d[128 + i] = s[8 + i];  // face 1 row 0 (cols 16..31)
    }
}

DEC_OS void boot(const DCore& c) {
    for (uint32_t w = 0; w < DS_WORDS; ++w) {
        *ds_ptr(w) = 0;
    }
    const uint32_t h0x = cra(DC_H0_X), h0y = cra(DC_H0_Y);
    const uint32_t sem_arr = get_semaphore(2), sem_go = get_semaphore(3);
    noc_semaphore_inc(get_noc_addr(h0x, h0y, sem_arr), 1);
    if (c.has(DR_H0)) {
        WAYPOINT("DBOT");
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        noc_async_read_page(0, bdram(DC_CTRL, 64), ds_addr(DS_CTRL));
        // Also load fast_token_ids[2080] (8320 B = 130 x 64B pages) into H0's CB_SYNC once at boot!
        const auto v_acc = bdram(DC_VOCAB, MAX_FAST_VOCAB_PAD * 4u);
        noc_async_read_page(0, v_acc, cbase(CB_SYNC) + DS_VOCAB_OFF);
        noc_async_read_barrier();
        invalidate_l1_cache();
        noc_async_write_multicast(
            ds_addr(DS_CTRL),
            dmcast(cra(DC_ALL_X0), cra(DC_ALL_Y0), cra(DC_ALL_X1), cra(DC_ALL_Y1), ds_addr(DS_CTRL)),
            64,
            NCORES - 1,
            false);
        noc_async_write_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(
            sem_go,
            dmcast(cra(DC_ALL_X0), cra(DC_ALL_Y0), cra(DC_ALL_X1), cra(DC_ALL_Y1), sem_go),
            NCORES - 1);
        noc_async_writes_flushed();
    }
    WAYPOINT("DBGO");
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
}

bool kv_pending = false;

FORCE_INLINE void prefetch_pre_kv(const DCore& c, uint32_t layer, uint32_t k0, uint32_t nk) {
    if (!c.has(DR_PREUNIT) || layer >= N_LAYERS) {
        return;
    }
    cb_reserve_back(CB_KV8, 2 * MAX_PRE_PER_CH * DH_T);
    const uint32_t dst = get_write_ptr(CB_KV8);
    const auto kc = TensorAccessor(bacc_pre_kv, cra(DC_PRE_K + layer), T8);
    const auto vc = TensorAccessor(bacc_pre_kv, cra(DC_PRE_V + layer), T8);
    for (uint32_t i = 0; i < nk; ++i) {
        for (uint32_t d = 0; d < DH_T; ++d) {
            noc_async_read_page((k0 + i) * DH_T + d, kc, dst + (i * DH_T + d) * T8);
            noc_async_read_page((k0 + i) * DH_T + d, vc, dst + ((MAX_PRE_PER_CH + i) * DH_T + d) * T8);
        }
    }
    kv_pending = true;
}

FORCE_INLINE void land_pre_kv() {
    if (kv_pending) {
        WAYPOINT("DKVR");
        noc_async_read_barrier();
        cb_push_back(CB_KV8, 2 * MAX_PRE_PER_CH * DH_T);
        kv_pending = false;
    }
}

DEC_OS void load_dec_kv_pass(const DCore& c, uint32_t layer, uint32_t t0, uint32_t n_tiles, uint32_t& kv_seq) {
    ++kv_seq;
    const uint32_t dkx = cra(DC_DKVL_X), dky = cra(DC_DKVL_Y);
    cb_reserve_back(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
    if (c.has(DR_DKVLEAD)) {
        const auto kc = bdram(DC_DEC_K + layer, T16);
        const auto vc = bdram(DC_DEC_V + layer, T16);
        const uint32_t kv_base = get_write_ptr(CB_KV16);
        for (uint32_t i = 0; i < n_tiles; ++i) {
            for (uint32_t d = 0; d < DH_T; ++d) {
                noc_async_read_page((t0 + i) * DH_T + d, kc, kv_base + (i * DH_T + d) * T16);
                noc_async_read_page((t0 + i) * DH_T + d, vc, kv_base + ((MAX_DEC_PASS + i) * DH_T + d) * T16);
            }
        }
        noc_async_read_barrier();
        DWAIT_GE(DS_KV_RDY, 7u * kv_seq, "DKLR");
        const uint32_t wx0 = cra(DC_RW_X0), wx1 = cra(DC_RW_X1);
        const uint32_t ex0 = cra(DC_RE_X0), ex1 = cra(DC_RE_X1);
        const uint32_t y = cra(DC_DROW_Y);
        const uint32_t v_off = MAX_DEC_PASS * DH_T * T16;
        // West 3 peers (x=1..3, sender x=0 inside -> ndst=3) + East 4 peers (east_x..east_x+3 -> ndst=4)
        noc_async_write_multicast(kv_base, dmcast(wx0, y, wx1, y, kv_base), n_tiles * DH_T * T16, 3, true);
        noc_async_write_multicast(kv_base + v_off, dmcast(wx0, y, wx1, y, kv_base + v_off), n_tiles * DH_T * T16, 3, true);
        noc_async_writes_flushed();
        dmcast_flag(wx0, y, wx1, y, 3, 0, 0, 0, DS_SRC0 + 4, DS_KV_FLAG, kv_seq);
        noc_async_write_multicast(kv_base, dmcast(ex0, y, ex1, y, kv_base), n_tiles * DH_T * T16, 4, true);
        noc_async_write_multicast(kv_base + v_off, dmcast(ex0, y, ex1, y, kv_base + v_off), n_tiles * DH_T * T16, 4, true);
        noc_async_writes_flushed();
        dmcast_flag(ex0, y, ex1, y, 4, 0, 0, 0, DS_SRC0 + 5, DS_KV_FLAG, kv_seq);
        noc_async_write_barrier();
    } else {
        dinc(dkx, dky, DS_KV_RDY);
        DWAIT_GE(DS_KV_FLAG, kv_seq, "DKVF");
    }
    cb_push_back(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
}

// Helper: broadcast [tok_id, done] from H0 to ALL 110 cores (and push CB_SYNC token for H0's own TRISC!)
DEC_OS void h0_broadcast_tok(uint32_t tok_id, uint32_t done, uint32_t& tok_seq) {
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
    cb_reserve_back(CB_SYNC, 1);
    cb_push_back(CB_SYNC, 1);
}

// Helper on H0: multicast 64 tiles already in CB_IN0 to 64 Owners -> gather 64 argmax pairs -> return token_id!
DEC_OS uint32_t h0_run_lm_head(uint32_t& lm_rdy, uint32_t& lm_flg, uint32_t& lm_arr) {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t mwx0 = cra(DC_MW_X0), mwy0 = cra(DC_MW_Y0), mwx1 = cra(DC_MW_X1), mwy1 = cra(DC_MW_Y1);
    const uint32_t mex0 = cra(DC_ME_X0), mey0 = cra(DC_ME_Y0), mex1 = cra(DC_ME_X1), mey1 = cra(DC_ME_Y1);

    lm_rdy += 64u;
    DWAIT_GE(DS_LM_RDY, lm_rdy, "H0LR");
    ++lm_flg;
    dmcast_flag(mwx0, mwy0, mwx1, mwy1, 32, in0, in0, D_T * T16, DS_SRC0 + 0, DS_LM_FLAG, lm_flg);
    dmcast_flag(mex0, mey0, mex1, mey1, 32, in0, in0, D_T * T16, DS_SRC0 + 1, DS_LM_FLAG, lm_flg);
    noc_async_write_barrier();

    lm_arr += 64u;
    DWAIT_GE(DS_LM_ARR, lm_arr, "H0LA");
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
    volatile tt_l1_ptr uint32_t* vocab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + DS_VOCAB_OFF);
    return vocab[best_idx];
}

// Helper on Owner BRISC: scan 1 or 2 fp32 logit tiles from CB_S_OUT -> send (best_ord, best_idx) to H0!
DEC_OS void owner_run_lm_head(
    const DCore& c, uint32_t h0x, uint32_t h0y, uint32_t n_fast_vocab, uint32_t& lm_flg) {
    cb_reserve_back(CB_IN0, D_T);
    dinc(h0x, h0y, DS_LM_RDY);
    ++lm_flg;
    DWAIT_GE(DS_LM_FLAG, lm_flg, "DOLM");
    cb_push_back(CB_IN0, D_T);

    int32_t best_ord = static_cast<int32_t>(0x80000000u);  // -inf sentinel
    uint32_t best_idx = 0u;
    for (uint32_t t = 0u; t < c.lm_tiles; ++t) {
        cb_wait_front(CB_S_OUT, 1);
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_S_OUT));
        const uint32_t col_base = (c.owner_m + t) * 32u;
        // Face 0 row 0 (cols 0..15) at uint32 offsets 0..15; Face 1 row 0 (cols 16..31) at 256..271!
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t idx = col_base + j;
            if (idx < n_fast_vocab) {
                const int32_t v = f32_ordered(p[j]);
                if (v > best_ord) {
                    best_ord = v;
                    best_idx = idx;
                }
            }
        }
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t idx = col_base + 16u + j;
            if (idx < n_fast_vocab) {
                const int32_t v = f32_ordered(p[256u + j]);
                if (v > best_ord) {
                    best_ord = v;
                    best_idx = idx;
                }
            }
        }
        cb_pop_front(CB_S_OUT, 1);
    }
    volatile tt_l1_ptr uint32_t* loc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + DS_ARGMAX_OFF);
    loc[0] = static_cast<uint32_t>(best_ord);
    loc[1] = best_idx;
    asm volatile("fence" ::: "memory");
    noc_async_write(
        cbase(CB_SYNC) + DS_ARGMAX_OFF,
        get_noc_addr(h0x, h0y, cbase(CB_SYNC) + DS_ARGMAX_OFF + c.owner_m * 16u),
        16);
    noc_async_write_barrier();
    dinc(h0x, h0y, DS_LM_ARR);
}

DEC_OS void run_h0(uint32_t max_steps, uint32_t mode, uint32_t stop_id) {
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t rout = cbase(CB_ROUT);
    const uint32_t pwx0 = cra(DC_PW_X0), pwy0 = cra(DC_PW_Y0), pwx1 = cra(DC_PW_X1), pwy1 = cra(DC_PW_Y1);
    const uint32_t pex0 = cra(DC_PE_X0), pey0 = cra(DC_PE_Y0), pex1 = cra(DC_PE_X1), pey1 = cra(DC_PE_Y1);
    const uint32_t mwx0 = cra(DC_MW_X0), mwy0 = cra(DC_MW_Y0), mwx1 = cra(DC_MW_X1), mwy1 = cra(DC_MW_Y1);
    const uint32_t mex0 = cra(DC_ME_X0), mey0 = cra(DC_ME_Y0), mex1 = cra(DC_ME_X1), mey1 = cra(DC_ME_Y1);

    const bool do_init_lm = (mode & MODE_INIT_LMHEAD) != 0u;
    const bool do_loop_lm = (mode & MODE_LOOP_LMHEAD) != 0u;
    const bool do_stop_eos = (mode & MODE_STOP_ON_EOS) != 0u;
    const bool do_write_h = (mode & MODE_WRITE_HIDDEN) != 0u;
    const uint32_t n_decode_max = do_init_lm ? (max_steps > 0u ? max_steps - 1u : 0u) : max_steps;

    volatile tt_l1_ptr uint32_t* out_tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + DS_OUT_TOK_OFF);
    out_tok[0] = 0u;
    out_tok[1] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    out_tok[2] = out_tok[1];

    uint32_t n_gen = 0u;
    uint32_t x_arr = 0u, x_rdy = 0u, x_flg = 0u, r_flg = 0u;
    uint32_t xm_arr = 0u, xm_rdy = 0u, xm_flg = 0u, rp_flg = 0u;
    uint32_t lm_rdy = 0u, lm_flg = 0u, lm_arr = 0u, tok_seq = 0u;

    if (do_init_lm) {
        x_arr += 64u;
        DWAIT_GE(DS_X_ARR, x_arr, "H0IA");
        const uint32_t tok0 = h0_run_lm_head(lm_rdy, lm_flg, lm_arr);
        out_tok[4u + n_gen] = tok0;
        ++n_gen;
        out_tok[2] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        const uint32_t done = (n_decode_max == 0u || (do_stop_eos && tok0 == stop_id)) ? 1u : 0u;
        h0_broadcast_tok(tok0, done, tok_seq);
        if (done != 0u) {
            out_tok[0] = n_gen;
            out_tok[3] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
            asm volatile("fence" ::: "memory");
            noc_async_write_page(0, bdram(DC_OUT_TOKENS, OUT_TOK_WORDS * 4u), cbase(CB_SYNC) + DS_OUT_TOK_OFF);
            noc_async_write_barrier();
            return;
        }
    }

    for (uint32_t s = 0u; s < n_decode_max; ++s) {
        for (uint32_t l = 0u; l < N_LAYERS; ++l) {
            // 1. Gather raw x -> H0 TRISC computes r_1 + mcast raw x to 40 Pair cores (20W + 20E)
            cb_reserve_back(CB_IN0, D_T);
            x_arr += 64u;
            DWAIT_GE(DS_X_ARR, x_arr, "H0XA");
            cb_push_back(CB_IN0, D_T);
            x_rdy += 40u;
            DWAIT_GE(DS_X_RDY, x_rdy, "H0XR");
            ++x_flg;
            dmcast_flag(pwx0, pwy0, pwx1, pwy1, 20, in0, in0, D_T * T16, DS_SRC0 + 0, DS_X_FLAG, x_flg);
            dmcast_flag(pex0, pey0, pex1, pey1, 20, in0, in0, D_T * T16, DS_SRC0 + 1, DS_X_FLAG, x_flg);
            cb_wait_front(CB_ROUT, 1);
            ++r_flg;
            dmcast_flag(pwx0, pwy0, pwx1, pwy1, 20, rout, rout, T16, DS_SRC0 + 2, DS_R_FLAG, r_flg);
            dmcast_flag(pex0, pey0, pex1, pey1, 20, rout, rout, T16, DS_SRC0 + 3, DS_R_FLAG, r_flg);
            noc_async_write_barrier();
            cb_pop_front(CB_ROUT, 1);

            // 2. Gather raw x_mid -> H0 TRISC computes r_2 + mcast raw x_mid to 64 Main/MLP cores (32W + 32E)
            cb_reserve_back(CB_IN0, D_T);
            xm_arr += 64u;
            DWAIT_GE(DS_XM_ARR, xm_arr, "H0MA");
            cb_push_back(CB_IN0, D_T);
            xm_rdy += 64u;
            DWAIT_GE(DS_XM_RDY, xm_rdy, "H0MR");
            ++xm_flg;
            dmcast_flag(mwx0, mwy0, mwx1, mwy1, 32, in0, in0, D_T * T16, DS_SRC0 + 4, DS_XM_FLAG, xm_flg);
            dmcast_flag(mex0, mey0, mex1, mey1, 32, in0, in0, D_T * T16, DS_SRC0 + 5, DS_XM_FLAG, xm_flg);
            cb_wait_front(CB_ROUT, 1);
            ++rp_flg;
            dmcast_flag(mwx0, mwy0, mwx1, mwy1, 32, rout, rout, T16, DS_SRC0 + 0, DS_RP_FLAG, rp_flg);
            dmcast_flag(mex0, mey0, mex1, mey1, 32, rout, rout, T16, DS_SRC0 + 1, DS_RP_FLAG, rp_flg);
            noc_async_write_barrier();
            cb_pop_front(CB_ROUT, 1);
        }

        // End of step s: gather x_final from 64 Owners
        if (do_write_h) {
            cb_reserve_back(CB_IN0, D_T);
            x_arr += 64u;
            DWAIT_GE(DS_X_ARR, x_arr, "H0FA");
            cb_push_back(CB_IN0, D_T);
            cb_wait_front(CB_ROUT, 1);
            ++r_flg;
            dmcast_flag(mwx0, mwy0, mwx1, mwy1, 32, rout, rout, T16, DS_SRC0 + 2, DS_R_FLAG, r_flg);
            dmcast_flag(mex0, mey0, mex1, mey1, 32, rout, rout, T16, DS_SRC0 + 3, DS_R_FLAG, r_flg);
            noc_async_write_barrier();
            cb_pop_front(CB_ROUT, 1);
        }
        if (do_loop_lm) {
            if (!do_write_h) {
                x_arr += 64u;
                DWAIT_GE(DS_X_ARR, x_arr, "H0LA0");
            }
            const uint32_t next_tok = h0_run_lm_head(lm_rdy, lm_flg, lm_arr);
            out_tok[4u + n_gen] = next_tok;
            ++n_gen;
            const uint32_t done = ((s + 1u >= n_decode_max) || (do_stop_eos && next_tok == stop_id)) ? 1u : 0u;
            h0_broadcast_tok(next_tok, done, tok_seq);
            if (done != 0u) {
                break;
            }
        }
    }

    if (do_init_lm || do_loop_lm) {
        out_tok[0] = n_gen;
        out_tok[3] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        asm volatile("fence" ::: "memory");
        noc_async_write_page(0, bdram(DC_OUT_TOKENS, OUT_TOK_WORDS * 4u), cbase(CB_SYNC) + DS_OUT_TOK_OFF);
        noc_async_write_barrier();
    }
}

DEC_OS void run_h1(uint32_t max_steps, uint32_t mode) {
    const bool do_init_lm = (mode & MODE_INIT_LMHEAD) != 0u;
    const bool do_loop_lm = (mode & MODE_LOOP_LMHEAD) != 0u;
    const uint32_t n_decode_max = do_init_lm ? (max_steps > 0u ? max_steps - 1u : 0u) : max_steps;
    const uint32_t in0 = cbase(CB_IN0);
    const uint32_t mwx0 = cra(DC_MW_X0), mwy0 = cra(DC_MW_Y0), mwx1 = cra(DC_MW_X1), mwy1 = cra(DC_MW_Y1);
    const uint32_t mex0 = cra(DC_ME_X0), mey0 = cra(DC_ME_Y0), mex1 = cra(DC_ME_X1), mey1 = cra(DC_ME_Y1);
    uint32_t tok_seq = 0u, ctx_arr = 0u, ctx_rdy = 0u, ctx_flg = 0u;

    if (do_init_lm) {
        ++tok_seq;
        DWAIT_GE(DS_TOK_FLG, tok_seq, "H1T0");
        if (ds_ptr(DS_TOK_MSG)[1] != 0u) {
            return;
        }
    }
    for (uint32_t s = 0u; s < n_decode_max; ++s) {
        for (uint32_t l = 0u; l < N_LAYERS; ++l) {
            ctx_arr += H_Q;
            DWAIT_GE(DS_CTX_ARR, ctx_arr, "H1CA");
            ctx_rdy += 64u;
            DWAIT_GE(DS_CTX_RDY, ctx_rdy, "H1CR");
            ++ctx_flg;
            dmcast_flag(mwx0, mwy0, mwx1, mwy1, 32, in0, in0, D_T * T16, DS_SRC0 + 0, DS_CTX_FLAG, ctx_flg);
            dmcast_flag(mex0, mey0, mex1, mey1, 32, in0, in0, D_T * T16, DS_SRC0 + 1, DS_CTX_FLAG, ctx_flg);
            noc_async_write_barrier();
        }
        if (do_loop_lm) {
            ++tok_seq;
            DWAIT_GE(DS_TOK_FLG, tok_seq, "H1TS");
            if (ds_ptr(DS_TOK_MSG)[1] != 0u) {
                break;
            }
        }
    }
}

DEC_OS void run_kl(uint32_t start_step, uint32_t max_steps, uint32_t mode) {
    const bool do_init_lm = (mode & MODE_INIT_LMHEAD) != 0u;
    const bool do_loop_lm = (mode & MODE_LOOP_LMHEAD) != 0u;
    const uint32_t n_decode_max = do_init_lm ? (max_steps > 0u ? max_steps - 1u : 0u) : max_steps;
    const uint32_t ksv = cbase(CB_KSV);
    const uint32_t dkx = cra(DC_DKVL_X), dky = cra(DC_DKVL_Y);
    uint32_t tok_seq = 0u, kv_arr = 0u, dkv_rdy = 0u;

    if (do_init_lm) {
        ++tok_seq;
        DWAIT_GE(DS_TOK_FLG, tok_seq, "KLT0");
        if (ds_ptr(DS_TOK_MSG)[1] != 0u) {
            return;
        }
    }
    for (uint32_t s = 0u; s < n_decode_max; ++s) {
        const uint32_t step = start_step + s;
        const uint32_t dt = step >> 5;
        const uint32_t r_cur = step & 31u;
        const uint32_t foff = (r_cur >= 16u ? 1024u : 0u) + (r_cur & 15u) * 32u;
        for (uint32_t l = 0u; l < N_LAYERS; ++l) {
            kv_arr += 8u;
            DWAIT_GE(DS_KV_ARR, kv_arr, "KLKA");
            const auto dk = bdram(DC_DEC_K + l, T16);
            const auto dv = bdram(DC_DEC_V + l, T16);
            for (uint32_t d = 0u; d < DH_T; ++d) {
                const uint64_t dst_k = dk.get_noc_addr(dt * DH_T + d);
                const uint64_t dst_v = dv.get_noc_addr(dt * DH_T + d);
                const uint32_t sk = ksv + d * T16;
                const uint32_t sv = ksv + (DH_T + d) * T16;
                noc_async_write(sk + 0u, dst_k + foff, 32);
                noc_async_write(sk + 512u, dst_k + foff + 512u, 32);
                noc_async_write(sv + 0u, dst_v + foff, 32);
                noc_async_write(sv + 512u, dst_v + foff + 512u, 32);
            }
            noc_async_write_barrier();
            ++dkv_rdy;
            DWAIT_GE(DS_DKV_RDY, dkv_rdy, "KLRD");
            dinc(dkx, dky, DS_DKV_FLAG);
        }
        if (do_loop_lm) {
            ++tok_seq;
            DWAIT_GE(DS_TOK_FLG, tok_seq, "KLTS");
            if (ds_ptr(DS_TOK_MSG)[1] != 0u) {
                break;
            }
        }
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    DCore c;
    load_dcore(c);
    boot(c);

    uint32_t cur_tok = ds_ptr(DS_CTRL)[0];
    const uint32_t start_step = ds_ptr(DS_CTRL)[1];
    const uint32_t bos_row = ds_ptr(DS_CTRL)[4];
    const uint32_t ptv = ds_ptr(DS_CTRL)[3];
    const uint32_t max_steps = ds_ptr(DS_CTRL)[5];
    const uint32_t mode = ds_ptr(DS_CTRL)[6];
    const uint32_t stop_id = ds_ptr(DS_CTRL)[7];
    const uint32_t n_fast_vocab = ds_ptr(DS_CTRL)[8];

    const bool do_init_lm = (mode & MODE_INIT_LMHEAD) != 0u;
    const bool do_loop_lm = (mode & MODE_LOOP_LMHEAD) != 0u;
    const bool do_write_h = (mode & MODE_WRITE_HIDDEN) != 0u;
    const uint32_t n_decode_max = do_init_lm ? (max_steps > 0u ? max_steps - 1u : 0u) : max_steps;

    const uint32_t h0x = cra(DC_H0_X), h0y = cra(DC_H0_Y);
    const uint32_t h1x = cra(DC_H1_X), h1y = cra(DC_H1_Y);
    const uint32_t klx = cra(DC_KL_X), kly = cra(DC_KL_Y);

    const bool computes = c.has(DR_MAIN | DR_H0);
    if (computes) {
        cb_reserve_back(CB_SYNC, 1);
        cb_push_back(CB_SYNC, 1);
        cb_reserve_back(CB_CONST, N_CONSTS);
        const uint32_t ca = get_write_ptr(CB_CONST);
        const auto cst = bdram(DC_CONST, T16);
        for (uint32_t i = 0; i < N_CONSTS; ++i) {
            noc_async_read_page(i, cst, ca + i * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_CONST, N_CONSTS);
    }

    if (c.has(DR_H0)) {
        run_h0(max_steps, mode, stop_id);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }
    if (c.has(DR_H1)) {
        run_h1(max_steps, mode);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }
    if (c.has(DR_KL)) {
        run_kl(start_step, max_steps, mode);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }
    if (!c.has(DR_MAIN)) {
        return;
    }

    // Boot-once prefix attention mask load (resident across ALL tokens!)
    uint32_t pre_k0 = 0, pre_nk = 0;
    if (c.has(DR_PREUNIT)) {
        prefix_chunk_range(ptv, c.y, pre_k0, pre_nk);
        cb_reserve_back(CB_MSK, MAX_PRE_PER_CH);
        const uint32_t ma = get_write_ptr(CB_MSK);
        const auto mk = bdram(DC_VMASK, T16);
        for (uint32_t i = 0; i < pre_nk; ++i) {
            noc_async_read_page(pre_k0 + i, mk, ma + i * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_MSK, MAX_PRE_PER_CH);
    }

    uint32_t x_flg = 0u, r_flg = 0u, xm_flg = 0u, rp_flg = 0u;
    uint32_t q_arr = 0u, q_rdy = 0u, q_flg = 0u, dkv_flg = 0u, kv_seq = 0u;
    uint32_t part_arr = 0u, ctx_flg = 0u, h_arr = 0u, h_rdy = 0u, h_flg = 0u, red_arr = 0u;
    uint32_t lm_flg = 0u, tok_seq = 0u;

    // Optional initial lm_head on PREFIX out_hidden -> tok_0
    if (do_init_lm) {
        // Read 64 B slice of DRAM out_hidden -> fill_row0_tile into CB_XS -> send to H0 CB_IN0[owner_m]!
        const uint32_t stg = cbase(CB_XS) + T16;
        noc_async_read(bdram(DC_OUT_HIDDEN, 4096).get_noc_addr(0, c.owner_m * 64u), stg, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        fill_row0_tile(cbase(CB_XS), stg);
        asm volatile("fence" ::: "memory");
        noc_async_write(cbase(CB_XS), get_noc_addr(h0x, h0y, cbase(CB_IN0) + c.owner_m * T16), T16);
        noc_async_write_barrier();
        dinc(h0x, h0y, DS_X_ARR);

        owner_run_lm_head(c, h0x, h0y, n_fast_vocab, lm_flg);
        ++tok_seq;
        DWAIT_GE(DS_TOK_FLG, tok_seq, "DTK0");
        cur_tok = ds_ptr(DS_TOK_MSG)[0];
        const uint32_t done = ds_ptr(DS_TOK_MSG)[1];
        cb_reserve_back(CB_SYNC, 1);
        cb_push_back(CB_SYNC, 1);
        if (done != 0u) {
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            return;
        }
    }

    const uint32_t rwx0 = cra(DC_RW_X0), rwx1 = cra(DC_RW_X1);
    const uint32_t rex0 = cra(DC_RE_X0), rex1 = cra(DC_RE_X1);

    for (uint32_t s = 0u; s < n_decode_max; ++s) {
        const uint32_t step = start_step + s;
        const uint32_t cur_pos = bos_row + 1u + step;
        const uint32_t r_cur = step & 31u;
        const uint32_t n_dec = (step >> 5) + 1u;

        // Per-step boot: prefix KV prefetch(0), decode mask(r_cur), RoPE(cur_pos), token embed(cur_tok)
        if (c.has(DR_PREUNIT)) {
            prefetch_pre_kv(c, 0, pre_k0, pre_nk);
        }
        if (c.has(DR_DECUNIT)) {
            cb_reserve_back(CB_MSK, MAX_PRE_PER_CH);
            noc_async_read_page(r_cur, bdram(DC_CMASK, T16), get_write_ptr(CB_MSK));
            noc_async_read_barrier();
            cb_push_back(CB_MSK, MAX_PRE_PER_CH);
        }
        if (c.has(DR_PAIR) && c.pkind != PK_V) {
            const uint32_t stg = cbase(CB_XS);
            noc_async_read_page(cur_pos, bdram(DC_ROPE, 2048), stg);
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_reserve_back(CB_ROPE, 4);
            const uint32_t rb = get_write_ptr(CB_ROPE);
            const uint32_t base_off = (c.pkind == PK_Q) ? 0u : 1024u;
            const uint32_t j0 = c.pj, j1 = c.pj + 4u;
            fill_row0_tile(rb + 0 * T16, stg + base_off + j0 * 64u);
            fill_row0_tile(rb + 1 * T16, stg + base_off + 512u + j0 * 64u);
            fill_row0_tile(rb + 2 * T16, stg + base_off + j1 * 64u);
            fill_row0_tile(rb + 3 * T16, stg + base_off + 512u + j1 * 64u);
            cb_push_back(CB_ROPE, 4);
        }
        // Owner token embedding lookup -> CB_EMB -> TRISC scales to CB_XRES + CB_XS -> send x_0 to H0!
        {
            const uint32_t stg = cbase(CB_XS) + T16;
            noc_async_read(bdram(DC_EMB, 4096).get_noc_addr(cur_tok, c.owner_m * 64u), stg, 64);
            noc_async_read_barrier();
            invalidate_l1_cache();
            cb_reserve_back(CB_EMB, 1);
            fill_row0_tile(get_write_ptr(CB_EMB), stg);
            cb_push_back(CB_EMB, 1);

            cb_wait_front(CB_XS, 1);
            noc_async_write(get_read_ptr(CB_XS), get_noc_addr(h0x, h0y, cbase(CB_IN0) + c.owner_m * T16), T16);
            noc_async_write_barrier();
            dinc(h0x, h0y, DS_X_ARR);
            cb_pop_front(CB_XS, 1);
        }

        // ---- 18 Layers (ZERO global barriers!) ----
        for (uint32_t l = 0u; l < N_LAYERS; ++l) {
            // Phase 1+2: QKV + overlapped r_1 + RoPE
            if (c.has(DR_PAIR)) {
                cb_reserve_back(CB_IN0, D_T);
                dinc(h0x, h0y, DS_X_RDY);
                ++x_flg;
                DWAIT_GE(DS_X_FLAG, x_flg, "DPXF");
                cb_push_back(CB_IN0, D_T);
                cb_reserve_back(CB_ROUT, 1);
                ++r_flg;
                DWAIT_GE(DS_R_FLAG, r_flg, "DPRF");
                cb_push_back(CB_ROUT, 1);

                cb_wait_front(CB_QKVO, 2);
                const uint32_t src = get_read_ptr(CB_QKVO);
                if (c.pkind == PK_Q) {
                    const uint32_t qb = cbase(CB_Q);
                    noc_async_write(src + 0 * T16, get_noc_addr(c.col0x, c.col0y, qb + c.pj * T16), T16);
                    noc_async_write(src + 1 * T16, get_noc_addr(c.col0x, c.col0y, qb + (c.pj + 4u) * T16), T16);
                    noc_async_write_barrier();
                    dinc(c.col0x, c.col0y, DS_Q_ARR);
                } else {
                    const uint32_t off = (c.pkind == PK_V) ? DH_T : 0u;
                    const uint32_t kb = cbase(CB_KSV);
                    noc_async_write(src + 0 * T16, get_noc_addr(klx, kly, kb + (off + c.pj) * T16), T16);
                    noc_async_write(src + 1 * T16, get_noc_addr(klx, kly, kb + (off + c.pj + 4u) * T16), T16);
                    noc_async_write_barrier();
                    dinc(klx, kly, DS_KV_ARR);
                }
                cb_pop_front(CB_QKVO, 2);
            }

            // Phase 3: Q mcast + L1 pre_kv / DRAM dec_kv + Attention + Merge + ctx -> H1
            if (c.has(DR_MERGER)) {
                land_pre_kv();
                q_arr += 4u;
                DWAIT_GE(DS_Q_ARR, q_arr, "DMQA");
                q_rdy += 6u;
                DWAIT_GE(DS_Q_RDY, q_rdy, "DMQR");
                cb_reserve_back(CB_Q, DH_T);
                ++q_flg;
                dmcast_flag(
                    c.nocx, c.col_y0, c.nocx, c.col_y1, 6, cbase(CB_Q), cbase(CB_Q), DH_T * T16, DS_SRC0 + 0,
                    DS_Q_FLAG, q_flg);
                noc_async_write_barrier();
                cb_push_back(CB_Q, DH_T);
            } else if (c.has(DR_UNIT)) {
                if (c.has(DR_PREUNIT)) {
                    land_pre_kv();
                }
                cb_reserve_back(CB_Q, DH_T);
                dinc(c.col0x, c.col0y, DS_Q_RDY);
                ++q_flg;
                DWAIT_GE(DS_Q_FLAG, q_flg, "DUQF");
                cb_push_back(CB_Q, DH_T);
                if (c.has(DR_DECUNIT)) {
                    if (c.has(DR_DKVLEAD)) {
                        dinc(klx, kly, DS_DKV_RDY);
                        ++dkv_flg;
                        DWAIT_GE(DS_DKV_FLAG, dkv_flg, "DDKF");
                    }
                    if (n_dec <= MAX_DEC_PASS) {
                        load_dec_kv_pass(c, l, 0, n_dec, kv_seq);
                    } else {
                        load_dec_kv_pass(c, l, 0, MAX_DEC_PASS, kv_seq);
                        load_dec_kv_pass(c, l, MAX_DEC_PASS, n_dec - MAX_DEC_PASS, kv_seq);
                    }
                }
                const bool two_pass = c.has(DR_DECUNIT) && (n_dec > MAX_DEC_PASS);
                const uint32_t o_cb = two_pass ? CB_CTXO : CB_OP;
                const uint32_t m_cb = two_pass ? CB_M2 : CB_MLOC;
                const uint32_t l_cb = two_pass ? CB_S_OUT : CB_LLOC;
                cb_wait_front(o_cb, DH_T);
                cb_wait_front(m_cb, 1);
                cb_wait_front(l_cb, 1);
                const uint32_t slot = c.y - 1u;
                noc_async_write(get_read_ptr(o_cb), get_noc_addr(c.col0x, c.col0y, cbase(CB_PART) + slot * DH_T * T16), DH_T * T16);
                noc_async_write(get_read_ptr(m_cb), get_noc_addr(c.col0x, c.col0y, cbase(CB_PM) + slot * T16), T16);
                noc_async_write(get_read_ptr(l_cb), get_noc_addr(c.col0x, c.col0y, cbase(CB_PL) + slot * T32), T32);
                noc_async_write_barrier();
                dinc(c.col0x, c.col0y, DS_PART_ARR);
                cb_pop_front(o_cb, DH_T);
                cb_pop_front(m_cb, 1);
                cb_pop_front(l_cb, 1);
            }
            if (c.has(DR_MERGER)) {
                cb_reserve_back(CB_PART, 6 * DH_T);
                cb_reserve_back(CB_PM, 6);
                cb_reserve_back(CB_PL, 6);
                part_arr += 6u;
                DWAIT_GE(DS_PART_ARR, part_arr, "DMPA");
                cb_push_back(CB_PART, 6 * DH_T);
                cb_push_back(CB_PM, 6);
                cb_push_back(CB_PL, 6);
                cb_wait_front(CB_CTXO, DH_T);
                noc_async_write(get_read_ptr(CB_CTXO), get_noc_addr(h1x, h1y, cbase(CB_IN0) + c.ci * DH_T * T16), DH_T * T16);
                noc_async_write_barrier();
                dinc(h1x, h1y, DS_CTX_ARR);
                cb_pop_front(CB_CTXO, DH_T);
            }

            // Phase 4: O_proj + Res1 -> send raw x_mid to H0
            cb_reserve_back(CB_IN0, D_T);
            dinc(h1x, h1y, DS_CTX_RDY);
            ++ctx_flg;
            DWAIT_GE(DS_CTX_FLAG, ctx_flg, "DOCF");
            cb_push_back(CB_IN0, D_T);

            cb_wait_front(CB_XS, 1);
            noc_async_write(get_read_ptr(CB_XS), get_noc_addr(h0x, h0y, cbase(CB_IN0) + c.owner_m * T16), T16);
            noc_async_write_barrier();
            dinc(h0x, h0y, DS_XM_ARR);
            cb_pop_front(CB_XS, 1);

            // Phase 5: Gate|Up + overlapped r_2 + Row AllGather (2-rect row mcast) + overlapped prefetch_pre_kv(l+1)!
            cb_reserve_back(CB_IN0, D_T);
            dinc(h0x, h0y, DS_XM_RDY);
            ++xm_flg;
            DWAIT_GE(DS_XM_FLAG, xm_flg, "DMMF");
            cb_push_back(CB_IN0, D_T);
            cb_reserve_back(CB_ROUT, 1);
            ++rp_flg;
            DWAIT_GE(DS_RP_FLAG, rp_flg, "DMR2");
            cb_push_back(CB_ROUT, 1);

            prefetch_pre_kv(c, l + 1u, pre_k0, pre_nk);

            cb_wait_front(CB_H, 8);
            noc_async_write(get_read_ptr(CB_H), get_noc_addr(c.row0x, c.row0y, cbase(CB_HG) + c.ci * 8u * T16), 8u * T16);
            noc_async_write_barrier();
            dinc(c.row0x, c.row0y, DS_H_ARR);
            cb_pop_front(CB_H, 8);

            if (c.has(DR_ROWLEAD)) {
                h_arr += 8u;
                DWAIT_GE(DS_H_ARR, h_arr, "DRHA");
                h_rdy += 7u;
                DWAIT_GE(DS_H_RDY, h_rdy, "DRHR");
                cb_reserve_back(CB_HG, KG_H_TILES);
                ++h_flg;
                dmcast_flag(rwx0, c.nocy, rwx1, c.nocy, 3, cbase(CB_HG), cbase(CB_HG), KG_H_TILES * T16, DS_SRC0 + 1, DS_H_FLAG, h_flg);
                dmcast_flag(rex0, c.nocy, rex1, c.nocy, 4, cbase(CB_HG), cbase(CB_HG), KG_H_TILES * T16, DS_SRC0 + 2, DS_H_FLAG, h_flg);
                noc_async_write_barrier();
                cb_push_back(CB_HG, KG_H_TILES);
            } else {
                cb_reserve_back(CB_HG, KG_H_TILES);
                dinc(c.row0x, c.row0y, DS_H_RDY);
                ++h_flg;
                DWAIT_GE(DS_H_FLAG, h_flg, "DRHF");
                cb_push_back(CB_HG, KG_H_TILES);
            }

            // Phase 6: Down ct=4 full-fp32 partials -> SAME-COLUMN Owners (1 barrier total!)
            const uint32_t red_dst = cbase(CB_RED) + c.y * T32;
            for (uint32_t grp = 0u; grp < 2u; ++grp) {
                cb_wait_front(CB_DP, 4);
                const uint32_t src = get_read_ptr(CB_DP);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    noc_async_write(src + j * T32, get_noc_addr(c.nocx, c.col_nocy[grp * 4u + j], red_dst), T32);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_DP, 4);
            }
            noc_async_write_barrier();
            for (uint32_t k_out = 0u; k_out < 8u; ++k_out) {
                dinc(c.nocx, c.col_nocy[k_out], DS_RED_ARR);
            }

            // Owner 8-way full-fp32 reduce + Res2 -> send raw x_next to H0
            cb_reserve_back(CB_RED, N_KGROUPS);
            red_arr += N_KGROUPS;
            DWAIT_GE(DS_RED_ARR, red_arr, "DORA");
            cb_push_back(CB_RED, N_KGROUPS);

            cb_wait_front(CB_XS, 1);
            noc_async_write(get_read_ptr(CB_XS), get_noc_addr(h0x, h0y, cbase(CB_IN0) + c.owner_m * T16), T16);
            noc_async_write_barrier();
            dinc(h0x, h0y, DS_X_ARR);
            cb_pop_front(CB_XS, 1);
        }

        // End of step s: optional DRAM out_hidden write AND/OR on-device lm_head + EOS check!
        if (do_write_h) {
            // Note: PAIR cores (y=0..4) advanced r_flg by 18; non-PAIR owners (y=5..7) stayed at r_flg=0 -> sync via global step count!
            const uint32_t r_target = (s + 1u) * (N_LAYERS + 1u);
            r_flg = r_target;
            cb_reserve_back(CB_ROUT, 1);
            DWAIT_GE(DS_R_FLAG, r_target, "DORF");
            cb_push_back(CB_ROUT, 1);

            cb_wait_front(CB_XS, 1);
            const uint32_t src = get_read_ptr(CB_XS);
            const uint64_t dst0 = bdram(DC_OUT_HIDDEN, 4096).get_noc_addr(0, c.owner_m * 64u);
            noc_async_write(src, dst0, 32);
            noc_async_write(src + 512u, dst0 + 32u, 32);
            noc_async_write_barrier();
            cb_pop_front(CB_XS, 1);
        }
        if (do_loop_lm) {
            owner_run_lm_head(c, h0x, h0y, n_fast_vocab, lm_flg);
            ++tok_seq;
            DWAIT_GE(DS_TOK_FLG, tok_seq, "DTKS");
            cur_tok = ds_ptr(DS_TOK_MSG)[0];
            const uint32_t done = ds_ptr(DS_TOK_MSG)[1];
            cb_reserve_back(CB_SYNC, 1);
            cb_push_back(CB_SYNC, 1);
            if (done != 0u) {
                break;
            }
        }
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
