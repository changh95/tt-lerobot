// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// pi0_fast Stage 3 (FAST_DECODE), BRISC (NoC 1):
//   - Boot barrier & per-phase global barriers
//   - Outgoing peer writes & DRAM writes: RMSNorm s_m / r / x_norm, QKV outputs & decode_kv row append,
//     Attention parts & merger ctx, MLP h & Down partials, and Final RMSNorm out_hidden DRAM write.
#include "dec_dm.hpp"

using namespace dec;

namespace {

constexpr auto bacc_dram = TensorAccessorArgs<DT_ACC>();
FORCE_INLINE auto bdram(uint32_t arg, uint32_t page) { return TensorAccessor(bacc_dram, cra(arg), page); }

struct BTrack {
    uint32_t r_flg = 0;
    uint32_t bar = 0;
};

DEC_OS void boot(const DCore& c) {
    for (uint32_t w = 0; w < DS_WORDS; ++w) {
        *ds_ptr(w) = 0;
    }
    const uint32_t sem_arr = get_semaphore(2), sem_go = get_semaphore(3);
    noc_semaphore_inc(get_noc_addr(c.hubx, c.huby, sem_arr), 1);
    if (c.has(DR_HUB)) {
        WAYPOINT("DBOT");
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NCORES);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go) = 1;
        noc_semaphore_set_multicast(
            sem_go,
            dmcast(cra(DC_ALL_X0), cra(DC_ALL_Y0), cra(DC_ALL_X1), cra(DC_ALL_Y1), sem_go),
            NCORES - 1);
        noc_async_writes_flushed();
    }
    WAYPOINT("DBGO");
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
}

DEC_OS void br_barrier(const DCore& c, BTrack& tr) {
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    ++tr.bar;
    DWAIT_GE(DS_NCDONE, tr.bar, "DBNC");
    dinc(c.hubx, c.huby, DS_ARR);
    if (c.has(DR_HUB)) {
        DWAIT_GE(DS_ARR, NCORES * tr.bar, "DBHB");
        *ds_ptr(DS_GO) = tr.bar;
        dmcast_flag(
            cra(DC_ALL_X0),
            cra(DC_ALL_Y0),
            cra(DC_ALL_X1),
            cra(DC_ALL_Y1),
            NCORES - 1,
            0,
            0,
            0,
            DS_SRC_GO,
            DS_GO,
            tr.bar);
        noc_async_writes_flushed();
    }
    DWAIT_GE(DS_GO, tr.bar, "DBGW");
}

DEC_OS void rms_br(const DCore& c, BTrack& tr, bool write_out_hidden) {
    // 1. Owners send local s_m (1 fp32 tile) to col leader (x, 0) at slot y of CB_SUM
    if (c.has(DR_MAIN)) {
        cb_wait_front(CB_S_OUT, 1);
        const uint32_t dst = cbase(CB_SUM) + c.y * T32;
        noc_async_write(get_read_ptr(CB_S_OUT), get_noc_addr(c.col0x, c.col0y, dst), T32);
        noc_async_write_barrier();
        dinc(c.col0x, c.col0y, DS_COL_ARR);
        cb_pop_front(CB_S_OUT, 1);
    }
    // 2. Col leaders (x, 0) send column sum (1 fp32 tile) to HUB at slot x of CB_SUM
    if (c.has(DR_MERGER)) {
        cb_wait_front(CB_S_OUT, 1);
        const uint32_t dst = cbase(CB_SUM) + c.x * T32;
        noc_async_write(get_read_ptr(CB_S_OUT), get_noc_addr(c.hubx, c.huby, dst), T32);
        noc_async_write_barrier();
        dinc(c.hubx, c.huby, DS_HUB_ARR);
        cb_pop_front(CB_S_OUT, 1);
    }
    // 3. HUB multicasts r (1 fp32 tile from CB_R) to all 64 owners (0..7, 0..7)
    if (c.has(DR_HUB)) {
        cb_wait_front(CB_R, 1);
        ++tr.r_flg;
        dmcast_flag(
            cra(DC_MAIN_X0),
            cra(DC_MAIN_Y0),
            cra(DC_MAIN_X1),
            cra(DC_MAIN_Y1),
            64,
            get_read_ptr(CB_R),
            cbase(CB_R),
            T32,
            DS_SRC_F,
            DS_R_FLAG,
            tr.r_flg);
        noc_async_write_barrier();
        cb_pop_front(CB_R, 1);
    }
    // 4. Owners send x_norm (1 bf16 tile from CB_XS) to HUB or directly to DRAM out_hidden!
    if (c.has(DR_MAIN)) {
        cb_wait_front(CB_XS, 1);
        const uint32_t src = get_read_ptr(CB_XS);
        const uint32_t m = c.x * 8 + c.y;
        if (write_out_hidden) {
            const uint64_t dst0 = bdram(DC_OUT_HIDDEN, 4096).get_noc_addr(0, m * 64u);
            noc_async_write(src, dst0, 32);
            noc_async_write(src + 512u, dst0 + 32u, 32);
            noc_async_writes_flushed();
        } else {
            const uint32_t dst = cbase(CB_IN0) + m * T16;
            noc_async_write(src, get_noc_addr(c.hubx, c.huby, dst), T16);
            noc_async_write_barrier();
            dinc(c.hubx, c.huby, DS_X_ARR);
        }
        cb_pop_front(CB_XS, 1);
    }
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    DCore c;
    load_dcore(c);
    boot(c);

    // Wait for ctrl multicast from HUB NCRISC
    DWAIT_GE(DS_CTRL_FLG, 1, "DBCTR");
    invalidate_l1_cache();
    const uint32_t step = ds_ptr(DS_CTRL)[1];
    const uint32_t dt = step >> 5;
    const uint32_t r_cur = step & 31u;
    const uint32_t n_dec = dt + 1;
    const uint32_t face_row_off = (r_cur >= 16u ? 1024u : 0u) + (r_cur & 15u) * 32u;

    BTrack tr;
    // Boot barrier
    br_barrier(c, tr);

    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        // ---- Phase 1: RMSNorm 1 ----
        rms_br(c, tr, false);
        br_barrier(c, tr);

        // ---- Phase 2: QKV outputs -> Q leader OR decode_kv DRAM append ----
        if (c.has(DR_PAIR)) {
            cb_wait_front(CB_QKVO, 2);
            const uint32_t src = get_read_ptr(CB_QKVO);
            if (c.x < 8) {
                // Q pair core -> Q leader (x, 0) CB_Q slots y and y + 4
                const uint32_t qb = cbase(CB_Q);
                noc_async_write(src + 0 * T16, get_noc_addr(c.col0x, c.col0y, qb + c.y * T16), T16);
                noc_async_write(src + 1 * T16, get_noc_addr(c.col0x, c.col0y, qb + (c.y + 4) * T16), T16);
                noc_async_write_barrier();
                dinc(c.col0x, c.col0y, DS_Q_ARR);
            } else {
                // K (x==8) or V (x==9) pair core -> write row 0 into DRAM decode_kv[l] row `step`
                const auto dkv = bdram((c.x == 8 ? DC_DEC_K : DC_DEC_V) + l, T16);
                const uint64_t t0 = dkv.get_noc_addr(dt * DH_T + c.y);
                const uint64_t t1 = dkv.get_noc_addr(dt * DH_T + c.y + 4);
                noc_async_write(src + 0 * T16 + 0u, t0 + face_row_off, 32);
                noc_async_write(src + 0 * T16 + 512u, t0 + face_row_off + 512u, 32);
                noc_async_write(src + 1 * T16 + 0u, t1 + face_row_off, 32);
                noc_async_write(src + 1 * T16 + 512u, t1 + face_row_off + 512u, 32);
                noc_async_writes_flushed();
            }
            cb_pop_front(CB_QKVO, 2);
        }
        br_barrier(c, tr);

        // ---- Phase 3: Attention unit part send + Merger ctx send ----
        if (c.has(DR_UNIT)) {
            const bool two_pass = (c.y == DEC_CH) && (n_dec > MAX_DEC_PASS);
            const uint32_t o_cb = two_pass ? CB_CTXO : CB_OP;
            const uint32_t m_cb = two_pass ? CB_M2 : CB_MLOC;
            const uint32_t l_cb = two_pass ? CB_S_OUT : CB_LLOC;
            cb_wait_front(o_cb, DH_T);
            cb_wait_front(m_cb, 1);
            cb_wait_front(l_cb, 1);
            const uint32_t ch = c.y;
            noc_async_write(
                get_read_ptr(o_cb),
                get_noc_addr(c.col0x, c.col0y, cbase(CB_PART) + ch * DH_T * T16),
                DH_T * T16);
            noc_async_write(
                get_read_ptr(m_cb),
                get_noc_addr(c.col0x, c.col0y, cbase(CB_PM) + ch * T16),
                T16);
            noc_async_write(
                get_read_ptr(l_cb),
                get_noc_addr(c.col0x, c.col0y, cbase(CB_PL) + ch * T32),
                T32);
            noc_async_write_barrier();
            dinc(c.col0x, c.col0y, DS_PART_ARR);
            cb_pop_front(o_cb, DH_T);
            cb_pop_front(m_cb, 1);
            cb_pop_front(l_cb, 1);
        }
        if (c.has(DR_MERGER)) {
            cb_wait_front(CB_CTXO, DH_T);
            const uint32_t dst = cbase(CB_IN0) + c.x * DH_T * T16;
            noc_async_write(get_read_ptr(CB_CTXO), get_noc_addr(c.hubx, c.huby, dst), DH_T * T16);
            noc_async_write_barrier();
            dinc(c.hubx, c.huby, DS_CTX_ARR);
            cb_pop_front(CB_CTXO, DH_T);
        }
        br_barrier(c, tr);

        // ---- Phase 4: O_proj (local) + RMSNorm 2 ----
        rms_br(c, tr, false);
        br_barrier(c, tr);

        // ---- Phase 5: Gate|Up local h -> row leader (0, y) ----
        if (c.has(DR_MAIN)) {
            cb_wait_front(CB_H, 8);
            const uint32_t dst = cbase(CB_HG) + c.x * 8 * T16;
            noc_async_write(get_read_ptr(CB_H), get_noc_addr(c.row0x, c.row0y, dst), 8 * T16);
            noc_async_write_barrier();
            dinc(c.row0x, c.row0y, DS_H_ARR);
            cb_pop_front(CB_H, 8);
        }
        br_barrier(c, tr);

        // ---- Phase 6: Down partials -> owners in same column x ----
        if (c.has(DR_MAIN)) {
            for (uint32_t k_out = 0; k_out < 8; ++k_out) {
                cb_wait_front(CB_DP, 1);
                const uint32_t dst = cbase(CB_RED) + c.y * T32;
                noc_async_write(get_read_ptr(CB_DP), get_noc_addr(c.nocx, c.nocy[k_out], dst), T32);
                noc_async_write_barrier();
                dinc(c.nocx, c.nocy[k_out], DS_RED_ARR);
                cb_pop_front(CB_DP, 1);
            }
        }
        br_barrier(c, tr);
    }

    // ---- Epilogue: Final RMSNorm -> DRAM out_hidden ----
    rms_br(c, tr, true);
    br_barrier(c, tr);
}
