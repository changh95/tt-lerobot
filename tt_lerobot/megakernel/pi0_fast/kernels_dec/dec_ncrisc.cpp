// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0_fast Stage 3 (FAST_DECODE), NCRISC (NoC 0):
//   - Boot: ctrl wait, constants load, token embedding row-0 gather (owners), RoPE row-0 load (Q/K pair cores)
//   - Per layer: double-buffered DRAM bank weight streaming (QKV bf16, O/UG/Down bfp8),
//     KV chunk DRAM reads + row multicast (KV leaders), and landing CB synchronization for TRISC.
#include "dec_dm.hpp"

using namespace dec;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<DT_ACC>();
FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }

// 4-in-flight non-blocking ring weight streamer into 4-slot CB ring (W_SLOTS = 4, DPAGE_T = 16).
DEC_OS void stream_w(
    uint32_t cb, uint32_t bank, uint32_t arena_addr, uint32_t& off, uint32_t n_pages, uint32_t pb, uint32_t& wslot) {
    const uint32_t base = cbase(cb);
    uint32_t issued = 0, done = 0, in_flight = 0;
    uint32_t islot = wslot, dslot = wslot;
    while (done < n_pages) {
        if (in_flight > 0 && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + dslot)) {
            invalidate_l1_cache();
            asm volatile("" ::: "memory");
            cb_push_back(cb, DPAGE_T);
            dslot = (dslot + 1) & (W_SLOTS - 1);
            ++done;
            --in_flight;
        }
        if (issued < n_pages && in_flight < W_SLOTS && cb_free(cb) >= DPAGE_T * (in_flight + 1)) {
            noc_async_read_set_trid(1 + islot);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, arena_addr + off), base + islot * pb, pb);
            off += pb;
            islot = (islot + 1) & (W_SLOTS - 1);
            ++issued;
            ++in_flight;
        }
    }
    wslot = dslot;
    noc_async_read_set_trid(0);
}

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

struct NTrack {
    uint32_t col_arr = 0;
    uint32_t hub_arr = 0;
    uint32_t r_flg = 0;
    uint32_t x_arr = 0;
    uint32_t x_flg = 0;
    uint32_t q_arr = 0;
    uint32_t q_flg = 0;
    uint32_t kv_flg = 0;
    uint32_t part_arr = 0;
    uint32_t ctx_arr = 0;
    uint32_t ctx_flg = 0;
    uint32_t h_arr = 0;
    uint32_t h_flg = 0;
    uint32_t red_arr = 0;
    uint32_t bar = 0;
    uint32_t wslot16 = 0;
    uint32_t wslot8 = 0;
};

FORCE_INLINE void nc_barrier(NTrack& tr) {
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    ++tr.bar;
    *ds_ptr(DS_NCDONE) = tr.bar;
    DWAIT_GE(DS_GO, tr.bar, "DNGO");
}

DEC_OS void rms_nc(const DCore& c, NTrack& tr, bool mcast_consumers, bool to_pairs) {
    // 1. Col leaders (x, 0) wait for 8 owner s_m deposits -> push CB_SUM
    if (c.has(DR_MERGER)) {
        tr.col_arr += 8;
        DWAIT_GE(DS_COL_ARR, tr.col_arr, "DNCOL");
        cb_reserve_back(CB_SUM, 8);
        cb_push_back(CB_SUM, 8);
    }
    // 2. HUB waits for 8 col-sum deposits -> push CB_SUM (TRISC computes r -> BRISC mcasts r to 64 owners)
    if (c.has(DR_HUB)) {
        tr.hub_arr += 8;
        DWAIT_GE(DS_HUB_ARR, tr.hub_arr, "DNHUB");
        cb_reserve_back(CB_SUM, 8);
        cb_push_back(CB_SUM, 8);
    }
    // 3. Owners wait for r -> push CB_R (TRISC computes x_norm -> BRISC sends to HUB or out_hidden)
    if (c.has(DR_MAIN)) {
        ++tr.r_flg;
        DWAIT_GE(DS_R_FLAG, tr.r_flg, "DNRFL");
        cb_reserve_back(CB_R, 1);
        cb_push_back(CB_R, 1);
    }
    if (!mcast_consumers) {
        return;
    }
    // Increment x_flg unconditionally on every core so all cores stay in lockstep across RMS1 (to_pairs) & RMS2 (to_main)!
    ++tr.x_flg;
    // 4. HUB waits for 64 owner x_norm tiles -> multicasts CB_IN0 to consumers!
    if (c.has(DR_HUB)) {
        tr.x_arr += 64;
        DWAIT_GE(DS_X_ARR, tr.x_arr, "DNXAR");
        if (to_pairs) {
            dmcast_flag(
                cra(DC_PAIR_X0),
                cra(DC_PAIR_Y0),
                cra(DC_PAIR_X1),
                cra(DC_PAIR_Y1),
                40,
                cbase(CB_IN0),
                cbase(CB_IN0),
                64 * T16,
                DS_SRC_F,
                DS_X_FLAG,
                tr.x_flg);
        } else {
            dmcast_flag(
                cra(DC_MAIN_X0),
                cra(DC_MAIN_Y0),
                cra(DC_MAIN_X1),
                cra(DC_MAIN_Y1),
                64,
                cbase(CB_IN0),
                cbase(CB_IN0),
                64 * T16,
                DS_SRC_F,
                DS_X_FLAG,
                tr.x_flg);
        }
        noc_async_write_barrier();
    }
    const bool recv = to_pairs ? c.has(DR_PAIR) : c.has(DR_MAIN);
    if (recv) {
        DWAIT_GE(DS_X_FLAG, tr.x_flg, "DNXFL");
        cb_reserve_back(CB_IN0, 64);
        cb_push_back(CB_IN0, 64);
    }
}

DEC_OS void load_kv_and_mcast_prefix(const DCore& c, NTrack& tr, uint32_t layer, uint32_t ptv) {
    uint32_t k0 = 0, nk = 0;
    prefix_chunk_range(ptv, c.y, k0, nk);
    ++tr.kv_flg;
    if (c.has(DR_KVLEAD)) {
        const auto kc = dram(DC_PRE_K + layer, T8);
        const auto vc = dram(DC_PRE_V + layer, T8);
        const auto mk = dram(DC_VMASK, T16);
        const uint32_t kv_base = cbase(CB_KV8);
        const uint32_t m_base = cbase(CB_MSK);
        for (uint32_t i = 0; i < nk; ++i) {
            for (uint32_t d = 0; d < DH_T; ++d) {
                noc_async_read_page((k0 + i) * DH_T + d, kc, kv_base + (i * DH_T + d) * T8);
                noc_async_read_page((k0 + i) * DH_T + d, vc, kv_base + ((MAX_PRE_PER_CH + i) * DH_T + d) * T8);
            }
            noc_async_read_page(k0 + i, mk, m_base + i * T16);
        }
        noc_async_read_barrier();
        const uint32_t y = c.nocy[c.y];
        const uint32_t x0 = cra(DC_ROW7_X0), x1 = cra(DC_ROW7_X1);
        if (nk > 0) {
            // Multicast K tiles, V tiles, and mask tiles to (0..7, c.y) (sender inside -> ndst = 7)
            noc_async_write_multicast(kv_base, dmcast(x0, y, x1, y, kv_base), nk * DH_T * T8, 7, false);
            const uint32_t v_off = MAX_PRE_PER_CH * DH_T * T8;
            noc_async_write_multicast(kv_base + v_off, dmcast(x0, y, x1, y, kv_base + v_off), nk * DH_T * T8, 7, false);
            noc_async_write_multicast(m_base, dmcast(x0, y, x1, y, m_base), nk * T16, 7, false);
            noc_async_write_barrier();
        }
        *ds_ptr(DS_KV_FLAG) = tr.kv_flg;
        dmcast_flag(x0, y, x1, y, 7, 0, 0, 0, DS_SRC_F, DS_KV_FLAG, tr.kv_flg);
        noc_async_write_barrier();
    } else {
        DWAIT_GE(DS_KV_FLAG, tr.kv_flg, "DNKVP");
    }
    cb_reserve_back(CB_KV8, 2 * MAX_PRE_PER_CH * DH_T);
    cb_push_back(CB_KV8, 2 * MAX_PRE_PER_CH * DH_T);
    cb_reserve_back(CB_MSK, MAX_PRE_PER_CH);
    cb_push_back(CB_MSK, MAX_PRE_PER_CH);
}

DEC_OS void load_kv_and_mcast_decode_pass(
    const DCore& c, NTrack& tr, uint32_t layer, uint32_t t0, uint32_t n_tiles, bool mask_last, uint32_t r_cur) {
    ++tr.kv_flg;
    if (c.has(DR_KVLEAD)) {
        const auto kc = dram(DC_DEC_K + layer, T16);
        const auto vc = dram(DC_DEC_V + layer, T16);
        const auto cm = dram(DC_CMASK, T16);
        const uint32_t kv_base = cbase(CB_KV16);
        const uint32_t m_base = cbase(CB_MSK);
        for (uint32_t i = 0; i < n_tiles; ++i) {
            for (uint32_t d = 0; d < DH_T; ++d) {
                noc_async_read_page((t0 + i) * DH_T + d, kc, kv_base + (i * DH_T + d) * T16);
                noc_async_read_page((t0 + i) * DH_T + d, vc, kv_base + ((MAX_DEC_PASS + i) * DH_T + d) * T16);
            }
        }
        if (mask_last) {
            noc_async_read_page(r_cur, cm, m_base);
        }
        noc_async_read_barrier();
        const uint32_t y = c.nocy[c.y];
        const uint32_t x0 = cra(DC_ROW7_X0), x1 = cra(DC_ROW7_X1);
        noc_async_write_multicast(kv_base, dmcast(x0, y, x1, y, kv_base), n_tiles * DH_T * T16, 7, false);
        const uint32_t v_off = MAX_DEC_PASS * DH_T * T16;
        noc_async_write_multicast(kv_base + v_off, dmcast(x0, y, x1, y, kv_base + v_off), n_tiles * DH_T * T16, 7, false);
        if (mask_last) {
            noc_async_write_multicast(m_base, dmcast(x0, y, x1, y, m_base), T16, 7, false);
        }
        noc_async_write_barrier();
        *ds_ptr(DS_KV_FLAG) = tr.kv_flg;
        dmcast_flag(x0, y, x1, y, 7, 0, 0, 0, DS_SRC_F, DS_KV_FLAG, tr.kv_flg);
        noc_async_write_barrier();
    } else {
        DWAIT_GE(DS_KV_FLAG, tr.kv_flg, "DNKVD");
    }
    cb_reserve_back(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
    cb_push_back(CB_KV16, 2 * MAX_DEC_PASS * DH_T);
    cb_reserve_back(CB_MSK, MAX_PRE_PER_CH);
    cb_push_back(CB_MSK, MAX_PRE_PER_CH);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    DCore c;
    load_dcore(c);

    // Wait for BRISC boot barrier (sem 3)
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 1);

    // HUB reads 64-byte ctrl buffer and multicasts to all cores
    if (c.has(DR_HUB)) {
        noc_async_read_page(0, dram(DC_CTRL, 64), ds_addr(DS_CTRL));
        noc_async_read_barrier();
        *ds_ptr(DS_CTRL_FLG) = 1;
        dmcast_flag(
            cra(DC_ALL_X0),
            cra(DC_ALL_Y0),
            cra(DC_ALL_X1),
            cra(DC_ALL_Y1),
            NCORES - 1,
            ds_addr(DS_CTRL),
            ds_addr(DS_CTRL),
            64,
            DS_SRC_F,
            DS_CTRL_FLG,
            1);
        noc_async_write_barrier();
    } else {
        DWAIT_GE(DS_CTRL_FLG, 1, "DNCTR");
    }
    invalidate_l1_cache();
    const uint32_t token_id = ds_ptr(DS_CTRL)[0];
    const uint32_t step = ds_ptr(DS_CTRL)[1];
    const uint32_t cur_pos = ds_ptr(DS_CTRL)[2];
    const uint32_t ptv = ds_ptr(DS_CTRL)[3];
    const uint32_t dt = step >> 5;
    const uint32_t r_cur = step & 31u;
    const uint32_t n_dec = dt + 1;

    // Load constants once (ONES, IDENT, ZERO) on every core that runs TRISC
    if (c.has(DR_MAIN) || c.has(DR_PAIR) || c.has(DR_HUB)) {
        cb_reserve_back(CB_CONST, N_CONSTS);
        const uint32_t cb_a = get_write_ptr(CB_CONST);
        const auto cst = dram(DC_CONST, T16);
        for (uint32_t i = 0; i < N_CONSTS; ++i) {
            noc_async_read_page(i, cst, cb_a + i * T16);
        }
        noc_async_read_barrier();
        cb_push_back(CB_CONST, N_CONSTS);
    }

    // Load RoPE once on Q and K pair cores (x in 0..8, y in 0..3)
    if (c.has(DR_PAIR) && c.x < 9) {
        const uint32_t stg = cbase(CB_XS);  // 4 KB staging (unused during boot on x=8; owners load embed after!)
        noc_async_read_page(cur_pos, dram(DC_ROPE, 2048), stg);
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_reserve_back(CB_ROPE, 4);
        const uint32_t rb = get_write_ptr(CB_ROPE);
        const uint32_t base_off = (c.x < 8) ? 0u : 1024u;  // cosq(512B)|sinq(512B)|cosk(512B)|sink(512B)
        const uint32_t j0 = c.y, j1 = c.y + 4;
        fill_row0_tile(rb + 0 * T16, stg + base_off + j0 * 64u);          // cos_j
        fill_row0_tile(rb + 1 * T16, stg + base_off + 512u + j0 * 64u);   // sin_j
        fill_row0_tile(rb + 2 * T16, stg + base_off + j1 * 64u);          // cos_{j+4}
        fill_row0_tile(rb + 3 * T16, stg + base_off + 512u + j1 * 64u);   // sin_{j+4}
        cb_push_back(CB_ROPE, 4);
    }

    // Owners gather their 32-element slice of embed_tokens[token_id] -> CB_EMB -> TRISC scales to CB_XRES
    if (c.has(DR_MAIN)) {
        const uint32_t m = c.x * 8 + c.y;
        const uint32_t stg = cbase(CB_XS) + T16;  // raw staging before boot barrier
        noc_async_read(dram(DC_EMB, 4096).get_noc_addr(token_id, m * 64u), stg, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_reserve_back(CB_EMB, 1);
        fill_row0_tile(get_write_ptr(CB_EMB), stg);
        cb_push_back(CB_EMB, 1);
    }

    NTrack tr;

    // Boot barrier (ensures all cores have ctrl, consts, RoPE, and initial x_res)
    nc_barrier(tr);

    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        const uint32_t w16_addr = cra(DC_W16 + l);
        const uint32_t w8_addr = cra(DC_W8 + l);
        uint32_t off16 = c.off16;
        uint32_t off8 = c.off8;
        // ---- Phase 1: RMSNorm 1 + broadcast x_norm -> 40 pair cores ----
        rms_nc(c, tr, true, true);
        nc_barrier(tr);

        // ---- Phase 2: QKV + RoPE + KV DRAM append + Q multicast ----
        if (c.has(DR_PAIR)) {
            stream_w(CB_W16, c.bank16, w16_addr, off16, 8, DPAGE_T * T16, tr.wslot16);
        }
        // Q leaders (h, 0) wait for 4 pair deposits, multicast CB_Q down column h (rows 0..6)
        if (c.has(DR_MERGER)) {
            tr.q_arr += 4;
            DWAIT_GE(DS_Q_ARR, tr.q_arr, "DNQAR");
            ++tr.q_flg;
            *ds_ptr(DS_Q_FLAG) = tr.q_flg;
            dmcast_flag(
                c.nocx,
                c.nocy[0],
                c.nocx,
                c.nocy[N_ATTN_CH - 1],
                N_ATTN_CH - 1,
                cbase(CB_Q),
                cbase(CB_Q),
                DH_T * T16,
                DS_SRC_F,
                DS_Q_FLAG,
                tr.q_flg);
            noc_async_write_barrier();
        }
        if (c.has(DR_UNIT)) {
            if (!c.has(DR_MERGER)) {
                ++tr.q_flg;
                DWAIT_GE(DS_Q_FLAG, tr.q_flg, "DNQFL");
            }
            cb_reserve_back(CB_Q, DH_T);
            cb_push_back(CB_Q, DH_T);
        }
        nc_barrier(tr);

        // ---- Phase 3: Attention over [prefix_kv | decode_kv] + merge + ctx multicast ----
        if (c.has(DR_UNIT)) {
            if (c.y < N_PRE_CH) {
                load_kv_and_mcast_prefix(c, tr, l, ptv);
            } else {
                // Decode chunk c = 6
                if (n_dec <= MAX_DEC_PASS) {
                    load_kv_and_mcast_decode_pass(c, tr, l, 0, n_dec, true, r_cur);
                } else {
                    load_kv_and_mcast_decode_pass(c, tr, l, 0, MAX_DEC_PASS, false, r_cur);
                    load_kv_and_mcast_decode_pass(c, tr, l, MAX_DEC_PASS, n_dec - MAX_DEC_PASS, true, r_cur);
                }
            }
        }
        if (c.has(DR_MERGER)) {
            tr.part_arr += N_ATTN_CH;
            DWAIT_GE(DS_PART_ARR, tr.part_arr, "DNPRA");
            cb_reserve_back(CB_PART, N_ATTN_CH * DH_T);
            cb_reserve_back(CB_PM, N_ATTN_CH);
            cb_reserve_back(CB_PL, N_ATTN_CH);
            cb_push_back(CB_PART, N_ATTN_CH * DH_T);
            cb_push_back(CB_PM, N_ATTN_CH);
            cb_push_back(CB_PL, N_ATTN_CH);
        }
        if (c.has(DR_HUB)) {
            tr.ctx_arr += H_Q;
            DWAIT_GE(DS_CTX_ARR, tr.ctx_arr, "DNCTA");
            ++tr.ctx_flg;
            dmcast_flag(
                cra(DC_MAIN_X0),
                cra(DC_MAIN_Y0),
                cra(DC_MAIN_X1),
                cra(DC_MAIN_Y1),
                64,
                cbase(CB_IN0),
                cbase(CB_IN0),
                64 * T16,
                DS_SRC_F,
                DS_CTX_FLAG,
                tr.ctx_flg);
            noc_async_write_barrier();
        }
        if (c.has(DR_MAIN)) {
            ++tr.ctx_flg;
            DWAIT_GE(DS_CTX_FLAG, tr.ctx_flg, "DNCTF");
            cb_reserve_back(CB_IN0, 64);
            cb_push_back(CB_IN0, 64);
        }
        nc_barrier(tr);

        // ---- Phase 4: O_proj + Res1 + RMSNorm 2 + broadcast x_mid_norm -> 64 main cores ----
        if (c.has(DR_MAIN)) {
            stream_w(CB_W8, c.bank8, w8_addr, off8, 4, DPAGE_T * T8, tr.wslot8);
        }
        rms_nc(c, tr, true, false);
        nc_barrier(tr);

        // ---- Phase 5: Gate|Up + GeGLU + Row AllGather h -> CB_HG ----
        if (c.has(DR_MAIN)) {
            stream_w(CB_W8, c.bank8, w8_addr, off8, 64, DPAGE_T * T8, tr.wslot8);
        }
        if (c.has(DR_ROWLEAD)) {
            tr.h_arr += 8;
            DWAIT_GE(DS_H_ARR, tr.h_arr, "DNHAR");
            ++tr.h_flg;
            *ds_ptr(DS_H_FLAG) = tr.h_flg;
            const uint32_t y = c.nocy[c.y];
            dmcast_flag(
                cra(DC_ROW7_X0),
                y,
                cra(DC_ROW7_X1),
                y,
                7,
                cbase(CB_HG),
                cbase(CB_HG),
                64 * T16,
                DS_SRC_F,
                DS_H_FLAG,
                tr.h_flg);
            noc_async_write_barrier();
        }
        if (c.has(DR_MAIN)) {
            if (!c.has(DR_ROWLEAD)) {
                ++tr.h_flg;
                DWAIT_GE(DS_H_FLAG, tr.h_flg, "DNHFL");
            }
            cb_reserve_back(CB_HG, 64);
            cb_push_back(CB_HG, 64);
        }
        nc_barrier(tr);

        // ---- Phase 6: Down + Column Reduce + Res2 ----
        if (c.has(DR_MAIN)) {
            stream_w(CB_W8, c.bank8, w8_addr, off8, 32, DPAGE_T * T8, tr.wslot8);
            tr.red_arr += 8;
            DWAIT_GE(DS_RED_ARR, tr.red_arr, "DNRDA");
            cb_reserve_back(CB_RED, 8);
            cb_push_back(CB_RED, 8);
        }
        nc_barrier(tr);
    }

    // ---- Epilogue: Final RMSNorm -> out_hidden DRAM write ----
    rms_nc(c, tr, false, false);
    nc_barrier(tr);
}
