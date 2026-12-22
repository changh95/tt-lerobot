// SPDX-License-Identifier: Apache-2.0
//
// LaWAM DIT_PREP megakernel, BRISC (NoC 1): enc_vlm + 4 VLM cross K/V + 4 Image cross K/V.
#include "prep_dm.hpp"

using namespace dpx;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC0>();

FORCE_INLINE auto dram(uint32_t addr, uint32_t page_bytes) { return TensorAccessor(acc_dram, addr, page_bytes); }
FORCE_INLINE void rd16(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T16), l1); }
FORCE_INLINE void rd32(uint32_t addr, uint32_t page, uint32_t l1) { noc_async_read_page(page, dram(addr, T32), l1); }

FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (sync_read(w) < v) {
    }
}
FORCE_INLINE void wait_all(uint32_t w0, uint32_t n, uint32_t v) {
    for (uint32_t i = 0; i < n; ++i) {
        wait_ge(w0 + i, v);
    }
}
FORCE_INLINE void land(uint32_t cb, uint32_t cap) {
    cb_reserve_back(cb, cap);
    cb_push_back(cb, cap);
}

void row_mcast(uint32_t rowx0, uint32_t rowx1, uint32_t nocy, uint32_t src, uint32_t dst, uint32_t bytes,
               uint32_t flag_word, uint32_t src_word, uint32_t v) {
    const uint32_t srcw = sync_addr(W_SRC + src_word);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(srcw) = v;
    noc_async_write_multicast_loopback_src(src, mcast_addr(rowx0, nocy, rowx1, nocy, dst), bytes, C, true);
    noc_semaphore_set_multicast_loopback_src(srcw, mcast_addr(rowx0, nocy, rowx1, nocy, sync_addr(flag_word)), C);
    noc_async_writes_flushed();
}

void boot_barrier(uint32_t role) {
    const uint32_t sem_boot = get_semaphore(0);
    const uint32_t sem_go = get_semaphore(1);
    noc_semaphore_inc(get_noc_addr(ca(C_HUB_X), ca(C_HUB_Y), sem_boot), 1);
    noc_async_atomic_barrier();
    if (role & R_HUB) {
        volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_boot);
        const uint32_t nall = ca(C_N_ALL);
        while (true) {
            invalidate_l1_cache();
            if (*b >= nall) {
                break;
            }
        }
        volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go);
        *go = 1;
        noc_semaphore_set_multicast_loopback_src(
            sem_go, mcast_addr(ca(C_ALL_X0), ca(C_ALL_Y0), ca(C_ALL_X1), ca(C_ALL_Y1), sem_go), nall);
        noc_async_writes_flushed();
    }
    wait_go(sem_go);
}

}  // namespace

void kernel_main() {
    const uint32_t role = rt(A_ROLE);
    const uint32_t x = rt(A_X), y = rt(A_Y);
    const uint32_t y0 = rt(A_Y0), ny = rt(A_NY);
    const uint32_t kv0 = rt(A_KV0), nkv = rt(A_NKV);
    const uint32_t rowx0 = rt(A_ROWX0), rowx1 = rt(A_ROWX1), nocy = rt(A_NOCY);
    const uint32_t vlm_m = ca(C_VLM_M);

    for (uint32_t w = 0; w < N_SYNC; ++w) {
        *sync_ptr(w) = 0;
    }
    boot_barrier(role);

    // Load constants + enc_vlm LN gamma/beta
    cb_reserve_back(CB_CONST, N_CONST);
    for (uint32_t i = 0; i < N_CONST; ++i) {
        rd16(ca(C_CONST), i, get_write_ptr(CB_CONST) + i * T16);
    }
    cb_reserve_back(CB_LN, 2 * NY_MAX);
    {
        const uint32_t a = get_write_ptr(CB_LN);
        for (uint32_t j = 0; j < ny; ++j) {
            rd32(ca(C_LN), y0 + j, a + j * T32);
            rd32(ca(C_LN), VIS_T + y0 + j, a + (NY_MAX + j) * T32);
        }
    }
    // Phase A: read h_vlm row tile (clamped to 0 if y >= vlm_m)
    const uint32_t vr = y < vlm_m ? y : 0;
    cb_reserve_back(CB_HVLM, VLM_T);
    {
        const uint32_t a = get_write_ptr(CB_HVLM);
        for (uint32_t k = 0; k < VLM_T; ++k) {
            rd16(ca(C_HVLM), vr * VLM_T + k, a + k * T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_CONST, N_CONST);
    cb_push_back(CB_LN, 2 * NY_MAX);
    cb_push_back(CB_HVLM, VLM_T);

    // enc_vlm LayerNorm row stats + cond_vlm gather -> CB_CV[0..23]
    cb_wait_front(CB_STO, 1);
    row_mcast(rowx0, rowx1, nocy, get_read_ptr(CB_STO), cb_base(CB_STAT) + x * T32, T32, W_ST + x, SRC_ST, 1);
    cb_pop_front(CB_STO, 1);
    wait_all(W_ST, C, 1);
    land(CB_STAT, C_MAX);

    cb_wait_front(CB_OUT, OUT_CAP);
    row_mcast(rowx0, rowx1, nocy, get_read_ptr(CB_OUT), cb_base(CB_CV) + y0 * T16, ny * T16, W_CV + x, SRC_CV, 1);
    cb_pop_front(CB_OUT, OUT_CAP);
    wait_all(W_CV, C, 1);
    land(CB_CV, 2 * VIS_T);

    // Write 4 VLM cross blocks' K & V slices to kv_vlm (head-contiguous!)
    const auto kv_vlm = dram(ca(C_KVVLM), T16);
    for (uint32_t bi = 0; bi < N_VLM_BLK; ++bi) {
        cb_wait_front(CB_OUT, OUT_CAP);
        if (y < vlm_m) {
            const uint32_t s = get_read_ptr(CB_OUT);
            for (uint32_t j = 0; j < nkv; ++j) {
                const uint32_t col = kv0 + j;  // 0..31 = K, 32..63 = V
                const uint32_t is_v = col >> 5;
                const uint32_t hd = col & 31;
                const uint32_t h = hd >> 1;
                const uint32_t d = hd & 1;
                const uint32_t pg = ((h * N_VLM_BLK + bi) * 2 + is_v) * (vlm_m * HD_T) + y * HD_T + d;
                noc_async_write_page(pg, kv_vlm, s + j * T16);
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(CB_OUT, OUT_CAP);
    }

    // Phase B: read 2 image row tiles into CB_CV (k-major: k * 2 + r)
    // y = 0..3 -> h_t rows 2y, 2y+1; y = 4..7 -> h_t1_pred rows 2(y-4), 2(y-4)+1; y >= 8 -> dummy
    cb_reserve_back(CB_CV, 2 * VIS_T);
    {
        const uint32_t a = get_write_ptr(CB_CV);
        const uint32_t src_addr = (y < 4) ? ca(C_HT) : ca(C_HT1);
        const uint32_t base_r = (y < 4) ? (2 * y) : (y < 8 ? 2 * (y - 4) : 0);
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t k = 0; k < VIS_T; ++k) {
                rd16(src_addr, (base_r + r) * VIS_T + k, a + (k * 2 + r) * T16);
            }
        }
        noc_async_read_barrier();
    }
    cb_push_back(CB_CV, 2 * VIS_T);

    // Write 4 Image cross blocks' K & V slices (2 sub-blocks of <= KV_SB = 3 cols x 2 rows)
    const auto kv_img = dram(ca(C_KVIMG), T16);
    for (uint32_t bi = 0; bi < N_IMG_BLK; ++bi) {
        for (uint32_t j0 = 0; j0 < nkv; j0 += KV_SB) {
            const uint32_t nb = (nkv - j0) < KV_SB ? (nkv - j0) : KV_SB;
            cb_wait_front(CB_OUT, OUT_CAP);
            if (y < 8) {
                const uint32_t s = get_read_ptr(CB_OUT);
                for (uint32_t jj = 0; jj < nb; ++jj) {
                    const uint32_t col = kv0 + j0 + jj;
                    const uint32_t is_v = col >> 5;
                    const uint32_t hd = col & 31;
                    const uint32_t h = hd >> 1;
                    const uint32_t d = hd & 1;
                    for (uint32_t r = 0; r < 2; ++r) {
                        const uint32_t gr = 2 * y + r;
                        const uint32_t pg = ((h * N_IMG_BLK + bi) * 2 + is_v) * (IMG_M * HD_T) + gr * HD_T + d;
                        noc_async_write_page(pg, kv_img, s + (r * KV_SB + jj) * T16);
                    }
                }
                noc_async_writes_flushed();
            }
            cb_pop_front(CB_OUT, OUT_CAP);
        }
    }
    noc_async_full_barrier();
}
