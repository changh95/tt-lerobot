// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (FASTWAM_ACTION_LOOP) BRISC (NoC 1):
//   - All L1-to-L1 peer handoffs, Hub stats gathers, Hub activation multicasts (CB_XN, CB_CTX, CB_H),
//     and global hub barrier! Only 1 DRAM write in the entire program (final actions_out on core 0)!
#include "api/dataflow/dataflow_api.h"
#include "fa_defs.hpp"

using namespace fw;
using namespace fa;

namespace {

constexpr auto acc_dram = TensorAccessorArgs<CT_ACC>();

FORCE_INLINE auto dram(uint32_t arg, uint32_t page) { return TensorAccessor(acc_dram, cra(arg), page); }
FORCE_INLINE uint32_t s_addr(uint32_t w) { return cbase(CB_SYNC) + w * STRIDE; }
FORCE_INLINE volatile tt_l1_ptr uint32_t* s_ptr(uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_addr(w));
}
FORCE_INLINE uint32_t s_read(uint32_t w) {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    return *s_ptr(w);
}
FORCE_INLINE void wait_ge(uint32_t w, uint32_t v) {
    while (s_read(w) < v) {
    }
}

struct BState {
    uint32_t op_gen = 0;
    uint32_t gath = 0;
    uint32_t bcast = 0;
};

FW_NOINL void barrier(
    BState& st, bool is_hub, uint32_t hubx, uint32_t huby, uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1) {
    ++st.op_gen;
    wait_ge(S_NCDONE, st.op_gen);
    noc_async_write_barrier();
    if (is_hub) {
        wait_ge(S_ARR, (st.op_gen - 1) * (NCORES - 1));
        *s_ptr(S_SRC_GO) = st.op_gen;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_ARR)), 1);
        wait_ge(S_GO, st.op_gen);
    }
    *s_ptr(S_BRDONE) = st.op_gen;
    asm volatile("fence" ::: "memory");
}

FW_OS void send_and_inc(uint32_t src_l1, uint32_t nx, uint32_t ny, uint32_t dst_l1, uint32_t bytes, uint32_t sem_w) {
    noc_async_write(src_l1, get_noc_addr(nx, ny, dst_l1), bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(nx, ny, s_addr(sem_w)), 1);
}

FW_OS void bcast_peers(
    uint32_t src_l1, uint32_t dst_l1, uint32_t bytes, uint32_t base_peer, uint32_t n_peers, uint32_t sem_w,
    const uint8_t* cx, const uint8_t* cy) {
    for (uint32_t j = 0; j < n_peers; ++j) {
        const uint32_t p = base_peer + j;
        noc_async_write(src_l1, get_noc_addr(cx[p], cy[p], dst_l1), bytes);
    }
    noc_async_write_barrier();
    for (uint32_t j = 0; j < n_peers; ++j) {
        const uint32_t p = base_peer + j;
        noc_semaphore_inc(get_noc_addr(cx[p], cy[p], s_addr(sem_w)), 1);
    }
}

FW_OS void wait_pop_o32(uint32_t addr) {
    cb_point(CB_O32, addr, 1, T32);
    cb_wait_front(CB_O32, 1);
    cb_pop_front(CB_O32, 1);
}

FW_OS void hub_gather_mcast_fn(
    BState& st, bool is_hub, uint32_t n_senders, uint32_t base_l1, uint32_t total_bytes,
    uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1) {
    if (is_hub) {
        st.gath += n_senders;
        wait_ge(S_GATH, st.gath);
        noc_async_write_multicast(base_l1, mcast_addr(gx0, gy0, gx1, gy1, base_l1), total_bytes, NCORES - 1, false);
        noc_async_write_barrier();
    }
}

FW_OS void do_norm_brisc_fn(
    BState& st, uint32_t lin, bool is_hub, uint32_t A, uint32_t XN_BASE,
    uint32_t hubx, uint32_t huby, uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1,
    const uint8_t* core_x, const uint8_t* core_y) {
    if (lin < A_D) {
        cb_point(CB_O32, A + AN_O32, 2, T32);
        cb_wait_front(CB_O32, 2);
        send_and_inc(get_read_ptr(CB_O32), hubx, huby, A + AN_HUB_STAT + lin * 2 * T32, 2 * T32, S_STAT);
        cb_pop_front(CB_O32, 2);

        cb_point(CB_O16, A + AN_O16, 1, T16);
        cb_wait_front(CB_O16, 1);
        send_and_inc(get_read_ptr(CB_O16), hubx, huby, XN_BASE + lin * T16, T16, S_GATH);
        cb_pop_front(CB_O16, 1);
    } else if (is_hub) {
        cb_point(CB_O32, A + AN_HUB_O32, 2, T32);
        cb_wait_front(CB_O32, 2);
        bcast_peers(get_read_ptr(CB_O32), A + AN_MR, 2 * T32, 0, A_D, S_MR, core_x, core_y);
        cb_pop_front(CB_O32, 2);
        hub_gather_mcast_fn(st, true, A_D, XN_BASE, A_D * T16, gx0, gy0, gx1, gy1);
    }
    barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
}

FW_OS void do_oproj_brisc_fn(
    BState& st, uint32_t lin, bool is_hub, uint32_t A, uint32_t max_lin,
    uint32_t hubx, uint32_t huby, uint32_t gx0, uint32_t gy0, uint32_t gx1, uint32_t gy1,
    const uint8_t* core_x, const uint8_t* core_y) {
    if (lin >= A_D && lin < max_lin) {
        const uint32_t kg = lin / A_D;
        const uint32_t n = lin - kg * A_D;
        cb_point(CB_O32, A + AM_O32, 1, T32);
        cb_wait_front(CB_O32, 1);
        send_and_inc(get_read_ptr(CB_O32), core_x[n], core_y[n], A + AM_PART + (kg - 1) * T32, T32, S_PART);
        cb_pop_front(CB_O32, 1);
    } else if (lin < A_D) {
        wait_pop_o32(A + AM_O32);
    }
    barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");

    const uint32_t lin = rta(R_LIN);
    const uint32_t hubx = rta(R_HUBX), huby = rta(R_HUBY);
    const uint32_t hub2x = rta(R_HUB2X), hub2y = rta(R_HUB2Y);
    const uint32_t gx0 = rta(R_GX0), gy0 = rta(R_GY0), gx1 = rta(R_GX1), gy1 = rta(R_GY1);
    const bool is_hub = (lin == HUB_LIN);
    const bool is_hub2 = (lin == HUB2_LIN);
    const uint32_t num_steps = cra(C_NUM_STEPS);
    const uint32_t A = cbase(CB_ARENA);
    const uint32_t XN_BASE = cbase(CB_XN);
    const uint32_t CTX_BASE = cbase(CB_CTX);
    const uint32_t H_BASE = cbase(CB_H);

    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (COREXY_OFF >> 2); ++i) sb[i] = 0;
    asm volatile("fence" ::: "memory");

    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

    BState st;
    ++st.op_gen;
    wait_ge(S_NCDONE, st.op_gen);
    if (is_hub) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NCORES - 1);
        *s_ptr(S_SRC_GO) = st.op_gen;
        noc_semaphore_set_multicast(
            s_addr(S_SRC_GO), mcast_addr(gx0, gy0, gx1, gy1, s_addr(S_GO)), NCORES - 1);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_inc(get_noc_addr(hubx, huby, get_semaphore(0)), 1);
        wait_ge(S_GO, st.op_gen);
    }
    *s_ptr(S_BRDONE) = st.op_gen;
    asm volatile("fence" ::: "memory");

    const uint8_t* core_x = reinterpret_cast<const uint8_t*>(cbase(CB_SYNC) + COREXY_OFF);
    const uint8_t* core_y = core_x + 128;

    for (uint32_t s = 0; s < num_steps; ++s) {
        // ---- Step op 0: A_ENC ----
        if (lin == 0) {
            cb_point(CB_O16, A + EH_O16, 1, T16);
            cb_wait_front(CB_O16, 1);
            bcast_peers(get_read_ptr(CB_O16), XN_BASE, T16, 0, A_D, S_BCAST, core_x, core_y);
            cb_pop_front(CB_O16, 1);
        }
        if (lin < A_D) wait_pop_o32(A + EH_O32);
        barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);

        // ---- 30 ActionDiT layers ----
        for (uint32_t l = 0; l < A_L; ++l) {
            // 1. norm1 + mod_msa
            do_norm_brisc_fn(st, lin, is_hub, A, XN_BASE, hubx, huby, gx0, gy0, gx1, gy1, core_x, core_y);

            // 2. A_SA_ALL
            if (lin < 72) {
                const uint32_t role = lin / 24;
                const uint32_t h = lin - role * 24;
                if (role < 2) {
                    cb_point(CB_O32, A + AA_O32, 1, T32);
                    cb_wait_front(CB_O32, 1);
                    send_and_inc(
                        get_read_ptr(CB_O32), (role == 0) ? hubx : hub2x, (role == 0) ? huby : hub2y,
                        A + AA_H_STAT + h * T32, T32, S_STAT);
                    cb_pop_front(CB_O32, 1);
                }
                cb_point(CB_O16, A + AA_O16, 4, T16);
                cb_wait_front(CB_O16, 4);
                const uint32_t out_rd = get_read_ptr(CB_O16);
                if (role == SA_ROLE_Q) {
                    send_and_inc(out_rd, hubx, huby, CTX_BASE + h * 4 * T16, 4 * T16, S_GATH);
                } else {
                    const uint32_t dst_l1 = (role == SA_ROLE_K) ? (A + AA_K + 16 * T16) : (A + AA_V + 16 * T16);
                    send_and_inc(out_rd, core_x[h], core_y[h], dst_l1, 4 * T16, S_KV_ARR);
                }
                cb_pop_front(CB_O16, 4);
            } else if (is_hub || is_hub2) {
                cb_point(CB_O32, A + AA_H_O32, 1, T32);
                cb_wait_front(CB_O32, 1);
                bcast_peers(get_read_ptr(CB_O32), A + AA_MR, T32, is_hub ? 0 : 24, A_H, S_MR, core_x, core_y);
                cb_pop_front(CB_O32, 1);
                hub_gather_mcast_fn(st, is_hub, A_H, CTX_BASE, A_ATT * T16, gx0, gy0, gx1, gy1);
            }
            barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);

            // 3. A_O_PROJ (self_attn.o, 3x32 split-K)
            do_oproj_brisc_fn(st, lin, is_hub, A, 96, hubx, huby, gx0, gy0, gx1, gy1, core_x, core_y);

            // 4. norm3 affine
            do_norm_brisc_fn(st, lin, is_hub, A, XN_BASE, hubx, huby, gx0, gy0, gx1, gy1, core_x, core_y);

            // 5. A_CA_ALL (24 cores + Hub)
            if (lin < A_H) {
                cb_point(CB_O32, A + AA_O32, 1, T32);
                cb_wait_front(CB_O32, 1);
                send_and_inc(get_read_ptr(CB_O32), hubx, huby, A + AA_H_STAT + lin * T32, T32, S_STAT);
                cb_pop_front(CB_O32, 1);

                cb_point(CB_O16, A + AA_O16, 4, T16);
                cb_wait_front(CB_O16, 4);
                send_and_inc(get_read_ptr(CB_O16), hubx, huby, CTX_BASE + lin * 4 * T16, 4 * T16, S_GATH);
                cb_pop_front(CB_O16, 4);
            } else if (is_hub) {
                cb_point(CB_O32, A + AA_H_O32, 1, T32);
                cb_wait_front(CB_O32, 1);
                bcast_peers(get_read_ptr(CB_O32), A + AA_MR, T32, 0, A_H, S_MR, core_x, core_y);
                cb_pop_front(CB_O32, 1);
                hub_gather_mcast_fn(st, true, A_H, CTX_BASE, A_ATT * T16, gx0, gy0, gx1, gy1);
            }
            barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);

            // 6. A_O_PROJ (cross_attn.o, 3x32 split-K)
            do_oproj_brisc_fn(st, lin, is_hub, A, 96, hubx, huby, gx0, gy0, gx1, gy1, core_x, core_y);

            // 7. norm2 + mod_mlp
            do_norm_brisc_fn(st, lin, is_hub, A, XN_BASE, hubx, huby, gx0, gy0, gx1, gy1, core_x, core_y);

            // 8. A_FF0
            if (lin < 64) {
                cb_point(CB_O16, A + AM_O16, 2, T16);
                cb_wait_front(CB_O16, 2);
                send_and_inc(get_read_ptr(CB_O16), hubx, huby, H_BASE + lin * 2 * T16, 2 * T16, S_GATH);
                cb_pop_front(CB_O16, 2);
            } else if (is_hub) {
                hub_gather_mcast_fn(st, true, 64, H_BASE, A_F * T16, gx0, gy0, gx1, gy1);
            }
            barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);

            // 9. A_FF2 (2x32 split-K)
            do_oproj_brisc_fn(st, lin, is_hub, A, 64, hubx, huby, gx0, gy0, gx1, gy1, core_x, core_y);
        }  // end 30 layers

        // ---- Step op final: A_HEAD ----
        if (lin < A_D) {
            cb_point(CB_O16, A + EH_O16, 1, T16);
            cb_wait_front(CB_O16, 1);
            send_and_inc(get_read_ptr(CB_O16), core_x[0], core_y[0], XN_BASE + lin * T16, T16, S_GATH);
            cb_pop_front(CB_O16, 1);
        }
        if (lin == 0) {
            cb_point(CB_O32, A + EH_O32, 1, T32);
            cb_wait_front(CB_O32, 1);
            if (s + 1 == num_steps) {
                noc_async_write_page(0, dram(C_OUT, T32), get_read_ptr(CB_O32));
                noc_async_write_barrier();
            }
            cb_pop_front(CB_O32, 1);
        }
        barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
    }
}
