// SPDX-License-Identifier: Apache-2.0
//
// Stage 4 (LW_ACTION_LOOP) BRISC (NoC 1):
//   - All L1-to-L1 peer handoffs, Hub stats gathers, Hub activation multicasts (XN/CTX/H at A),
//     and global hub barrier! Only 3 fp32 DRAM tile writes in the entire program (final actions_out on core 0)!
#include "api/dataflow/dataflow_api.h"
#include "la_defs.hpp"

using namespace lw;
using namespace la;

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
};

LW_NOINL void barrier(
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
    const uint32_t A = cbase(CB_ARENA);

    volatile tt_l1_ptr uint32_t* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC));
    for (uint32_t i = 0; i < (COREXY_OFF >> 2); ++i) sb[i] = 0;
    asm volatile("fence" ::: "memory");

    noc_semaphore_inc(get_noc_addr(get_semaphore(1)), 1);

    // Hardware-zeroed boot barrier: guarantees ALL 110 cores finished zeroing CB_SYNC & loading COREXY + CTRL!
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
    const volatile tt_l1_ptr uint32_t* ctrl =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cbase(CB_SYNC) + CTRL_OFF);
    const uint32_t num_steps = ctrl[0];

    auto hub_gather_mcast = [&](uint32_t n_senders, uint32_t total_bytes) {
        if (is_hub) {
            st.gath += n_senders;
            wait_ge(S_GATH, st.gath);
            noc_async_write_multicast(A, mcast_addr(gx0, gy0, gx1, gy1, A), total_bytes, NCORES - 1, true);
            noc_async_write_barrier();
        }
    };

    for (uint32_t s = 0; s < num_steps; ++s) {
        // ---- Step op 0: A_ENC ----
        if (lin == 0) {
            cb_point(CB_O16, A + EH_O16, A_MT, T16);
            cb_wait_front(CB_O16, A_MT);
            const uint32_t src = get_read_ptr(CB_O16);
            for (uint32_t j = 0; j < A_D; ++j) {
                noc_async_write(src, get_noc_addr(core_x[j], core_y[j], A), A_MT * T16);
            }
            noc_async_write_barrier();
            for (uint32_t j = 0; j < A_D; ++j) {
                noc_semaphore_inc(get_noc_addr(core_x[j], core_y[j], s_addr(S_BCAST)), 1);
            }
            cb_pop_front(CB_O16, A_MT);
        }
        barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);

        // ---- 30 ActionExpert layers ----
        for (uint32_t l = 0; l < A_L; ++l) {
            auto do_norm_brisc = [&]() {
                if (lin < A_D) {
                    // 1) Send 6 local partial stats [x(0..2), x^2(3..5)] -> Hub
                    cb_point(CB_O32, A + AN_O32, A_MT * 2, T32);
                    cb_wait_front(CB_O32, A_MT * 2);
                    noc_async_write(
                        get_read_ptr(CB_O32),
                        get_noc_addr(hubx, huby, A + AN_HUB_STAT + lin * A_MT * 2 * T32),
                        A_MT * 2 * T32);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_STAT)), 1);
                    cb_pop_front(CB_O32, A_MT * 2);

                    // 2) Send 3 normalized bf16 tiles -> Hub XN [r=0..2][n=0..31] at A!
                    cb_point(CB_O16, A + AN_O16, A_MT, T16);
                    cb_wait_front(CB_O16, A_MT);
                    const uint32_t rd = get_read_ptr(CB_O16);
                    for (uint32_t r = 0; r < A_MT; ++r) {
                        noc_async_write(rd + r * T16, get_noc_addr(hubx, huby, A + (r * A_D + lin) * T16), T16);
                    }
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_GATH)), 1);
                    cb_pop_front(CB_O16, A_MT);
                } else if (is_hub) {
                    cb_point(CB_O32, A + AN_HUB_O32, A_MT * 2, T32);
                    cb_wait_front(CB_O32, A_MT * 2);
                    const uint32_t src = get_read_ptr(CB_O32);
                    for (uint32_t j = 0; j < A_D; ++j) {
                        noc_async_write(src, get_noc_addr(core_x[j], core_y[j], A + AN_MR), A_MT * 2 * T32);
                    }
                    noc_async_write_barrier();
                    for (uint32_t j = 0; j < A_D; ++j) {
                        noc_semaphore_inc(get_noc_addr(core_x[j], core_y[j], s_addr(S_MR)), 1);
                    }
                    cb_pop_front(CB_O32, A_MT * 2);

                    hub_gather_mcast(A_D, XN_BYTES);
                }
                barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
            };

            // 1. norm1 + mod_msa
            do_norm_brisc();

            // 2. A_SA_ALL
            if (lin < 72) {
                const uint32_t role = lin / 24;
                const uint32_t h = lin - role * 24;
                if (role < 2) {
                    const uint32_t hx = (role == 0) ? hubx : hub2x;
                    const uint32_t hy = (role == 0) ? huby : hub2y;
                    cb_point(CB_O32, A + AA_O32, A_MT, T32);
                    cb_wait_front(CB_O32, A_MT);
                    noc_async_write(
                        get_read_ptr(CB_O32), get_noc_addr(hx, hy, A + AA_H_STAT + h * A_MT * T32), A_MT * T32);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(hx, hy, s_addr(S_STAT)), 1);
                    cb_pop_front(CB_O32, A_MT);
                }
                cb_point(CB_O16, A + AA_O16, A_MT * 4, T16);
                cb_wait_front(CB_O16, A_MT * 4);
                const uint32_t out_rd = get_read_ptr(CB_O16);
                if (role == SA_ROLE_Q) {
                    // Scatter head h (4 cols) into Hub CTX slice-major [kg=h/8][r=0..2][col_in_kg=(h%8)*4]!
                    const uint32_t kg = h >> 3;
                    const uint32_t ck = (h & 7u) * 4;
                    for (uint32_t r = 0; r < A_MT; ++r) {
                        const uint32_t dst_off = ((kg * A_MT + r) * 32 + ck) * T16;
                        noc_async_write(out_rd + r * 4 * T16, get_noc_addr(hubx, huby, A + dst_off), 4 * T16);
                    }
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_GATH)), 1);
                } else {
                    // Send K_a (slots 80..91 of CB_K) or V_a (slots 80..91 of CB_V) to Q core h!
                    const uint32_t dst_l1 = (role == SA_ROLE_K) ? (A + AA_K + KV_VID * 4 * T16) : (A + AA_V + KV_VID * 4 * T16);
                    noc_async_write(out_rd, get_noc_addr(core_x[h], core_y[h], dst_l1), A_MT * 4 * T16);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(core_x[h], core_y[h], s_addr(S_KV_ARR)), 1);
                }
                cb_pop_front(CB_O16, A_MT * 4);
            } else if (is_hub || is_hub2) {
                cb_point(CB_O32, A + AA_H_O32, A_MT, T32);
                cb_wait_front(CB_O32, A_MT);
                const uint32_t src = get_read_ptr(CB_O32);
                const uint32_t base_peer = is_hub ? 0 : 24;
                for (uint32_t j = 0; j < A_H; ++j) {
                    const uint32_t peer = base_peer + j;
                    noc_async_write(src, get_noc_addr(core_x[peer], core_y[peer], A + AA_MR), A_MT * T32);
                }
                noc_async_write_barrier();
                for (uint32_t j = 0; j < A_H; ++j) {
                    const uint32_t peer = base_peer + j;
                    noc_semaphore_inc(get_noc_addr(core_x[peer], core_y[peer], s_addr(S_MR)), 1);
                }
                cb_pop_front(CB_O32, A_MT);

                if (is_hub) {
                    hub_gather_mcast(A_H, CTX_BYTES);
                }
            }
            barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);

            // 3. A_O_PROJ (self_attn.o, 3x32 split-K)
            if (lin >= A_D && lin < 96) {
                const uint32_t kg = lin / A_D;
                const uint32_t n = lin - kg * A_D;
                cb_point(CB_O32, A + AO_O32, A_MT, T32);
                cb_wait_front(CB_O32, A_MT);
                noc_async_write(
                    get_read_ptr(CB_O32),
                    get_noc_addr(core_x[n], core_y[n], A + AO_PART + (kg - 1) * A_MT * T32),
                    A_MT * T32);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(core_x[n], core_y[n], s_addr(S_PART)), 1);
                cb_pop_front(CB_O32, A_MT);
            }
            barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);

            // 4. norm2 (affine)
            do_norm_brisc();

            // 5. A_CA_ALL (24 cores + Hub)
            if (lin < A_H) {
                const uint32_t h = lin;
                cb_point(CB_O32, A + AA_O32, A_MT, T32);
                cb_wait_front(CB_O32, A_MT);
                noc_async_write(
                    get_read_ptr(CB_O32), get_noc_addr(hubx, huby, A + AA_H_STAT + h * A_MT * T32), A_MT * T32);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_STAT)), 1);
                cb_pop_front(CB_O32, A_MT);

                cb_point(CB_O16, A + AA_O16, A_MT * 4, T16);
                cb_wait_front(CB_O16, A_MT * 4);
                const uint32_t out_rd = get_read_ptr(CB_O16);
                const uint32_t kg = h >> 3;
                const uint32_t ck = (h & 7u) * 4;
                for (uint32_t r = 0; r < A_MT; ++r) {
                    const uint32_t dst_off = ((kg * A_MT + r) * 32 + ck) * T16;
                    noc_async_write(out_rd + r * 4 * T16, get_noc_addr(hubx, huby, A + dst_off), 4 * T16);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_GATH)), 1);
                cb_pop_front(CB_O16, A_MT * 4);
            } else if (is_hub) {
                cb_point(CB_O32, A + AA_H_O32, A_MT, T32);
                cb_wait_front(CB_O32, A_MT);
                const uint32_t src = get_read_ptr(CB_O32);
                for (uint32_t j = 0; j < A_H; ++j) {
                    noc_async_write(src, get_noc_addr(core_x[j], core_y[j], A + AA_MR), A_MT * T32);
                }
                noc_async_write_barrier();
                for (uint32_t j = 0; j < A_H; ++j) {
                    noc_semaphore_inc(get_noc_addr(core_x[j], core_y[j], s_addr(S_MR)), 1);
                }
                cb_pop_front(CB_O32, A_MT);

                hub_gather_mcast(A_H, CTX_BYTES);
            }
            barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);

            // 6. A_O_PROJ (cross_attn.o, 3x32 split-K)
            if (lin >= A_D && lin < 96) {
                const uint32_t kg = lin / A_D;
                const uint32_t n = lin - kg * A_D;
                cb_point(CB_O32, A + AO_O32, A_MT, T32);
                cb_wait_front(CB_O32, A_MT);
                noc_async_write(
                    get_read_ptr(CB_O32),
                    get_noc_addr(core_x[n], core_y[n], A + AO_PART + (kg - 1) * A_MT * T32),
                    A_MT * T32);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(core_x[n], core_y[n], s_addr(S_PART)), 1);
                cb_pop_front(CB_O32, A_MT);
            }
            barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);

            // 7. norm3 + mod_mlp
            do_norm_brisc();

            // 8. A_FF0 (64 cores scatter into Hub H slice-major [kg=lin/32][r=0..2][col_in_kg=(lin%32)*2]!)
            if (lin < 64) {
                cb_point(CB_O16, A + AF0_O16, A_MT * 2, T16);
                cb_wait_front(CB_O16, A_MT * 2);
                const uint32_t out_rd = get_read_ptr(CB_O16);
                const uint32_t kg = lin >> 5;
                const uint32_t ck = (lin & 31u) * 2;
                for (uint32_t r = 0; r < A_MT; ++r) {
                    const uint32_t dst_off = ((kg * A_MT + r) * 64 + ck) * T16;
                    noc_async_write(out_rd + r * 2 * T16, get_noc_addr(hubx, huby, A + dst_off), 2 * T16);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(hubx, huby, s_addr(S_GATH)), 1);
                cb_pop_front(CB_O16, A_MT * 2);
            } else if (is_hub) {
                hub_gather_mcast(64, H_BYTES);
            }
            barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);

            // 9. A_FF2 (2x32 split-K)
            if (lin >= A_D && lin < 64) {
                const uint32_t n = lin - A_D;
                cb_point(CB_O32, A + AF2_O32, A_MT, T32);
                cb_wait_front(CB_O32, A_MT);
                noc_async_write(get_read_ptr(CB_O32), get_noc_addr(core_x[n], core_y[n], A + AF2_PART), A_MT * T32);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(core_x[n], core_y[n], s_addr(S_PART)), 1);
                cb_pop_front(CB_O32, A_MT);
            }
            barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
        }

        // ---- Step op final: A_HEAD ----
        if (lin < A_D) {
            cb_point(CB_O16, A + EH_O16, A_MT, T16);
            cb_wait_front(CB_O16, A_MT);
            const uint32_t rd = get_read_ptr(CB_O16);
            for (uint32_t r = 0; r < A_MT; ++r) {
                noc_async_write(rd + r * T16, get_noc_addr(core_x[0], core_y[0], A + (r * A_D + lin) * T16), T16);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(core_x[0], core_y[0], s_addr(S_GATH)), 1);
            cb_pop_front(CB_O16, A_MT);
        }
        if (lin == 0 && (s + 1 == num_steps)) {
            cb_point(CB_O32, A + EH_O32, A_MT, T32);
            cb_wait_front(CB_O32, A_MT);
            const uint32_t rd = get_read_ptr(CB_O32);
            for (uint32_t r = 0; r < A_MT; ++r) {
                noc_async_write_page(r, dram(C_OUT, T32), rd + r * T32);
            }
            noc_async_write_barrier();
            cb_pop_front(CB_O32, A_MT);
        }
        barrier(st, is_hub, hubx, huby, gx0, gy0, gx1, gy1);
    }
}
