// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (EO1_DENOISE_LOOP) Persistent Megakernel — Zero-Global-Barrier Shared-Arena 36L Engine:
//   - ZERO global barriers inside the N-step x 36-layer flow-matching denoising loop!
//   - SHARES the EXACT SAME 3.01 GB 36-layer 8-bank bfp8 backbone arena (wl[0..35]) with Stage 2 (EO1_PREFIX)!
//   - Continuous depth-4 trid streaming on NCRISC across ops, layers, & Euler steps (150.00 pages/bank exact!)
//   - Dedicated Row-8 Prefix KV DRAM feeders overlapping 100% behind W_QKV!
//   - Exact causal FlashAttn over [prefix(PT tiles) | action(1 tile)] with shared-mu DC-shifted D_act!
//   - Folded action_in_proj + action_time_mlp_in, folded action_out_proj, exact fp32 Euler update on H0!
//   - Runtime num_steps (1..16) & dt (-1/N) read from 64B DRAM ctrl_buf -> ZERO trace recapture!
#pragma once
#include <cstdint>
#include "eo1_common.hpp"

#ifndef EO1_NCOL
#define EO1_NCOL 11
#endif
#ifndef EO1_EAST_X
#define EO1_EAST_X 5
#endif

namespace ed {

constexpr uint32_t NCOL = EO1_NCOL;
constexpr uint32_t EAST_X = EO1_EAST_X;
static_assert(NCOL == 11 || NCOL == 12, "EO1_DENOISE_LOOP runs on 11x10 or 12x10");
static_assert(EAST_X >= 1 && EAST_X < NCOL, "Invalid EAST_X");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

// ------------------------------------------------------------------ Shared Qwen2.5-VL-3B constants (tiles)
constexpr uint32_t L_D = 64;         // 2048 / 32
constexpr uint32_t L_DP = 32;        // 32 owner pairs of ct=2
constexpr uint32_t L_HQ = 16;        // 16 Q heads
constexpr uint32_t L_HKV = 2;        // 2 KV heads
constexpr uint32_t L_GQA = 8;
constexpr uint32_t L_HD = 4;         // 128 / 32
constexpr uint32_t L_NQKV_Q = 20;    // 16 Q + 2 K + 2 V
constexpr uint32_t L_I = 352;        // 11008 -> 11264
constexpr uint32_t L_GU_Q = 176;     // 352 / 2 quads of ct=4
constexpr uint32_t L_DEPTH = 36;
constexpr uint32_t MAX_STEPS = 16;
constexpr uint32_t PAGE_TILES = 64;  // Uniform 64-tile = 69,632 B weight pages!
constexpr uint32_t PAGE_BYTES = PAGE_TILES * eo1::T8;

// ------------------------------------------------------------------ Exact 50/50 West/East column split (matches ep_defs.hpp!)
constexpr FORCE_INLINE uint32_t west_groups_50(uint32_t total) { return total >> 1; }
constexpr FORCE_INLINE uint32_t split_we_n(uint32_t total, uint32_t x) {
    const uint32_t w = west_groups_50(total);
    if (x < EAST_X) return w / EAST_X + ((x < (w % EAST_X)) ? 1u : 0u);
    const uint32_t e = total - w, ne = NCOL - EAST_X, lx = x - EAST_X;
    return e / ne + ((lx < (e % ne)) ? 1u : 0u);
}
constexpr FORCE_INLINE uint32_t split_we_0(uint32_t total, uint32_t x) {
    const uint32_t w = west_groups_50(total);
    if (x < EAST_X) {
        const uint32_t q = w / EAST_X, r = w % EAST_X;
        return x * q + ((x < r) ? x : r);
    }
    const uint32_t e = total - w, ne = NCOL - EAST_X, lx = x - EAST_X;
    const uint32_t q = e / ne, r = e % ne;
    return w + lx * q + ((lx < r) ? lx : r);
}
constexpr FORCE_INLINE uint32_t col_slot0(uint32_t total, uint32_t nq, uint32_t x) {
    const uint32_t x0 = (x < EAST_X) ? 0u : EAST_X;
    uint32_t sl = 0;
    for (uint32_t c = x0; c < x; ++c) sl += (split_we_n(total, c) * nq + 3u) >> 2;
    return sl;
}
// Split column's np_gu quads across 8 rows (y = 0..7)
constexpr FORCE_INLINE uint32_t split_col_n(uint32_t total, uint32_t y) {
    return total / 8u + ((y < (total % 8u)) ? 1u : 0u);
}
constexpr FORCE_INLINE uint32_t split_col_0(uint32_t total, uint32_t y) {
    const uint32_t q = total / 8u, r = total % 8u;
    return y * q + ((y < r) ? y : r);
}

// ------------------------------------------------------------------ Role bits
constexpr uint32_t R_ALL88   = 1u << 0;  // x=0..NCOL-1, y=0..7 (88 cores: W_GU)
constexpr uint32_t R_OWNER   = 1u << 1;  // 32 cores (y < split_we_n(32, x) <= 4): XRES, W_O, W_DOWN, act_in/out
constexpr uint32_t R_QKV     = 1u << 2;  // 20 cores (y < split_we_n(20, x) <= 2)
constexpr uint32_t R_Q       = 1u << 3;  // 16 cores (h = 0..15): Q head + causal FlashAttn
constexpr uint32_t R_K       = 1u << 4;  // 2 cores  (h = 16..17): K head + RoPE + D_act
constexpr uint32_t R_V       = 1u << 5;  // 2 cores  (h = 18..19): V head + b_v
constexpr uint32_t R_COLLEAD = 1u << 6;  // 11 cores (y == 0): vertical H gather + horizontal H multicast
constexpr uint32_t R_PHUB    = 1u << 7;  // 4 cores  (x=0..3, y=8): 8-owner fp32 partial sum hub
constexpr uint32_t R_KVK     = 1u << 8;  // 2 cores  (x=4,6, y=8): Prefix K DRAM -> R_Q(g) feeder
constexpr uint32_t R_KVV     = 1u << 9;  // 2 cores  (x=5,7, y=8): Prefix V DRAM -> R_Q(g) feeder
constexpr uint32_t R_H0      = 1u << 10; // (NCOL-1, 9): ctrl, NOISE, RMS rstd, XN/h_all hub, Euler x_t
constexpr uint32_t R_H1      = 1u << 11; // (NCOL-2, 9): CTX heads 0..7 hub -> R_OWNER
constexpr uint32_t R_H2      = 1u << 12; // (NCOL-3, 9): CTX heads 8..15 hub -> R_OWNER

// ------------------------------------------------------------------ Circular Buffers (0..29, strict 1P/1C, Full-Cap!)
constexpr uint32_t CB_W8      = 0;   // bfp8 W8_SLOTS*64: NCRISC -> UNPACK
constexpr uint32_t CB_IN0     = 1;   // bf16 64:  BRISC -> UNPACK (XN / CTX / h_all)
constexpr uint32_t CB_IN08    = 2;   // bf16 352 (in CB_SCRATCH): BRISC -> UNPACK (bf16 H for W_DOWN!)
constexpr uint32_t CB_K_PREF  = 3;   // bf16 (PT+1)*4 (in CB_SCRATCH): BRISC -> UNPACK
constexpr uint32_t CB_V_PREF  = 4;   // bf16 (PT+1)*4 (in CB_SCRATCH): BRISC -> UNPACK
constexpr uint32_t CB_Q       = 5;   // bf16 4 (in CB_SCRATCH):   PACK -> UNPACK
constexpr uint32_t CB_MSK     = 6;   // bf16 PT+1: BRISC -> UNPACK
constexpr uint32_t CB_SS      = 7;   // bf16 8 (in CB_SCRATCH):   PACK -> UNPACK
constexpr uint32_t CB_P       = 8;   // bf16 8 (in CB_SCRATCH):   PACK -> UNPACK
constexpr uint32_t CB_M       = 9;   // bf16 3 (in CB_SCRATCH):   PACK -> UNPACK
constexpr uint32_t CB_PL      = 10;  // fp32 3 UnpackToDestFp32 (in CB_SCRATCH)
constexpr uint32_t CB_OP      = 11;  // bf16 12 (in CB_SCRATCH):  PACK -> UNPACK
constexpr uint32_t CB_D       = 12;  // bf16 4 (in CB_SCRATCH):   PACK -> UNPACK
constexpr uint32_t CB_O16     = 13;  // bf16 4:   PACK -> BRISC
constexpr uint32_t CB_O32     = 14;  // fp32 4:   PACK -> BRISC
constexpr uint32_t CB_O8      = 15;  // bf16 6:   PACK -> BRISC (bf16 W_GU output: 4 or 6 tiles, full-cap 6!)
constexpr uint32_t CB_XRES    = 16;  // fp32 2 UnpackToDestFp32: PACK -> UNPACK
constexpr uint32_t CB_RSTD    = 17;  // fp32 1 UnpackToDestFp32: BRISC -> UNPACK
constexpr uint32_t CB_RED     = 18;  // fp32 8 Default FPU: BRISC -> UNPACK
constexpr uint32_t CB_XT      = 19;  // bf16 1:   BRISC -> UNPACK
constexpr uint32_t CB_BIAS    = 20;  // bf16 4:   BRISC -> UNPACK
constexpr uint32_t CB_TD      = 21;  // bf16 4:   BRISC -> UNPACK
constexpr uint32_t CB_ROPE    = 22;  // bf16 8:   BRISC -> UNPACK
constexpr uint32_t CB_BOOTW   = 23;  // bf16 4:   BRISC -> UNPACK
constexpr uint32_t CB_CONST   = 24;  // bf16 5:   BRISC -> UNPACK
constexpr uint32_t CB_CTRL    = 25;  // raw 64 B: BRISC -> UNPACK
constexpr uint32_t CB_SYNC    = 26;  // raw 2,048 B
constexpr uint32_t CB_GAM     = 27;  // raw 24,576 B
constexpr uint32_t CB_BOUT    = 28;  // fp32 1 UnpackToDestFp32: BRISC -> UNPACK
constexpr uint32_t CB_SCRATCH = 29;  // raw 720,896 B (352 * 2048 B bf16 H aliased with disjoint attn CBs!)
constexpr uint32_t N_CBS      = 30;

// Offsets inside CB_SCRATCH (720,896 B):
//   Phase 1a..1b (QKV + FlashAttn + final_norm): 0..370,688 B
//   Phase 1c..1d (bf16 H-gather + W_DOWN):       0..720,896 B (100% disjoint in time!)
constexpr uint32_t L1_S_H     = 0;
constexpr uint32_t L1_S_KPREF = 0;       // <= 17 * 4 * 2048 = 139,264 B
constexpr uint32_t L1_S_VPREF = 139264;  // <= 139,264 B (139,264..278,528)
constexpr uint32_t L1_S_Q     = 278528;  // 4 * 2048  = 8,192 B
constexpr uint32_t L1_S_SS    = 286720;  // 8 * 2048  = 16,384 B
constexpr uint32_t L1_S_P     = 303104;  // 8 * 2048  = 16,384 B
constexpr uint32_t L1_S_M     = 319488;  // 3 * 2048  = 6,144 B
constexpr uint32_t L1_S_PL    = 325632;  // 3 * 4096  = 12,288 B
constexpr uint32_t L1_S_OP    = 337920;  // 12 * 2048 = 24,576 B
constexpr uint32_t L1_S_D     = 362496;  // 4 * 2048  = 8,192 B (end = 370,688 <= 720,896!)

// CB_GAM offsets (within 24,576 B = 384 x 64 B):
//   Owner region (base 0):
//     norm_idx 0..72:    (norm_idx * 2 + t) * 64         -> 0 .. 9,344 B
//     b_act_in[s=0..15]: ((73 + s) * 2 + t) * 64         -> 9,344 .. 11,392 B
//     b_time_out:        (89 * 2 + t) * 64               -> 11,392 .. 11,520 B
//   QKV bias region (base 12,288):
//     b_q/b_v[l=0..35]:  12,288 + (l * 4 + d) * 64       -> 12,288 .. 21,504 B
constexpr uint32_t GAM_BYTES     = 24576;
constexpr uint32_t GAM_OWN_BSTEP = 73;
constexpr uint32_t GAM_OWN_BTOUT = 89;
constexpr uint32_t GAM_QKV_OFF   = 12288;

// Compact bias table C_BVEC (same as Stage 2: 36 * 72 vectors of 64B!):
constexpr uint32_t BV_BQ  = 0;
constexpr uint32_t BV_BV  = 64;
constexpr uint32_t BV_LAY = 72;

// ------------------------------------------------------------------ Sync words (128 x 16 B = 2,048 B)
constexpr uint32_t STRIDE      = 16;
constexpr uint32_t S_XT_RDY    = 0;   // H0: 32 Owner x_t ready credits
constexpr uint32_t S_XT_FLAG   = 1;   // H0 -> Owners x_t flag
constexpr uint32_t S_R_FLAG    = 2;   // H0 -> Owners RMS rstd flag
constexpr uint32_t S_XN_RDY    = 3;   // H0: XN / h_all ready credits (20 / 88 / 32)
constexpr uint32_t S_XN_FLAG   = 4;   // H0 -> compute XN / h_all flag
constexpr uint32_t S_KPREF_RDY = 5;   // R_KVK(g): 8 R_Q ready credits
constexpr uint32_t S_KPREF_FLG = 6;   // R_KVK(g) -> qrect_g K_prefix flag
constexpr uint32_t S_VPREF_RDY = 7;   // R_KVV(g): 8 R_Q ready credits
constexpr uint32_t S_VPREF_FLG = 8;   // R_KVV(g) -> qrect_g V_prefix flag
constexpr uint32_t S_KACT_RDY  = 9;   // R_K(g): 8 R_Q ready credits
constexpr uint32_t S_KACT_FLG  = 10;  // R_K(g) -> qrect_g K_act flag
constexpr uint32_t S_VACT_RDY  = 11;  // R_V(g): 8 R_Q ready credits
constexpr uint32_t S_VACT_FLG  = 12;  // R_V(g) -> qrect_g V_act flag
constexpr uint32_t S_CTX1_RDY  = 13;  // H1: 32 Owner CTX ready credits
constexpr uint32_t S_CTX1_FLG  = 14;  // H1 -> Owners CTX0..7 flag
constexpr uint32_t S_CTX2_RDY  = 15;  // H2: 32 Owner CTX ready credits
constexpr uint32_t S_CTX2_FLG  = 16;  // H2 -> Owners CTX8..15 flag
constexpr uint32_t S_H_TOK     = 17;  // Column leaders (10,0)->...->(0,0) H mcast token
constexpr uint32_t S_H_FLAG    = 18;  // (0,0) -> Owners H ready flag
constexpr uint32_t S_SRC0      = 20;  // 20..31: local flag write sources
constexpr uint32_t S_ST0       = 32;  // 32..39: 8 owners -> PHUB, or 4 PHUBs -> H0
constexpr uint32_t S_CTX0      = 40;  // 40..47: H1/H2: 8 R_Q -> hub
constexpr uint32_t S_COL0      = 48;  // 48..55: Col leader (x,0): 7 remote rows (y=1..7) H arrivals
constexpr uint32_t S_XN0       = 64;  // 64..95: H0: 32 Owner XN / h_all arrivals
constexpr uint32_t S_WORDS     = 96;
constexpr uint32_t SYNC_BYTES  = 2048;
constexpr uint32_t CTRL_BYTES  = 64;

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_PT       = 0;
constexpr uint32_t CT_MAX_PT   = 1;
constexpr uint32_t CT_W8_SLOTS = 2;
constexpr uint32_t CT_EPS_L    = 3;
constexpr uint32_t CT_INV_LD   = 4;
constexpr uint32_t CT_OFF_O    = 5;
constexpr uint32_t CT_OFF_GU   = 6;
constexpr uint32_t CT_OFF_DOWN = 7;
constexpr uint32_t CT_B0       = 8;   // 8..11: west DRAM bank IDs
constexpr uint32_t CT_B4       = 12;  // 12..15: east DRAM bank IDs
constexpr uint32_t CT_ACC_TILE = 16;  // TensorAccessorArgs for TILE (+ RM right after)

// ------------------------------------------------------------------ Per-core runtime args (BRISC & NCRISC)
constexpr uint32_t A_ROLE      = 0;
constexpr uint32_t A_X         = 1;
constexpr uint32_t A_Y         = 2;
constexpr uint32_t A_OWNER_ID  = 3;   // 0..31 on R_OWNER
constexpr uint32_t A_QKV_H     = 4;   // 0..19 on R_QKV (or g = 0/1 on R_KVK / R_KVV)
constexpr uint32_t A_PHUB_X    = 5;   // Owner's PHUB NoC x, y (or PHUB's slot in H0)
constexpr uint32_t A_PHUB_Y    = 6;
constexpr uint32_t A_PHUB_SLOT = 7;
constexpr uint32_t A_COLL_X    = 8;   // Column leader (x, 0) NoC x, y
constexpr uint32_t A_COLL_Y    = 9;
constexpr uint32_t A_LEFT_X    = 10;  // Next column leader (x-1, 0) NoC x, y for H mcast token chain
constexpr uint32_t A_LEFT_Y    = 11;
constexpr uint32_t A_KVK_X     = 12;  // R_Q: its R_KVK(g) NoC x, y
constexpr uint32_t A_KVK_Y     = 13;
constexpr uint32_t A_KVV_X     = 14;  // R_Q: its R_KVV(g) NoC x, y
constexpr uint32_t A_KVV_Y     = 15;
constexpr uint32_t A_RK_X      = 16;  // R_Q: its R_K(g) NoC x, y
constexpr uint32_t A_RK_Y      = 17;
constexpr uint32_t A_RV_X      = 18;  // R_Q: its R_V(g) NoC x, y
constexpr uint32_t A_RV_Y      = 19;
constexpr uint32_t A_N         = 20;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_K_ALL     = 0;   // bf16 [36 * 2 * MAX_PT * 32, 128] from Stage 2!
constexpr uint32_t C_V_ALL     = 1;   // bf16 [36 * 2 * MAX_PT * 32, 128] from Stage 2!
constexpr uint32_t C_DEN_MASK  = 2;   // bf16 [32, (PT + 1) * 32]
constexpr uint32_t C_ACT_ROPE  = 3;   // bf16 [8 * 32, 32]
constexpr uint32_t C_ACT_KTAB  = 4;   // bf16 [36 * 2 * 4 * 32, 32] (D_act[l, g])
constexpr uint32_t C_GAM       = 5;   // bf16 RM [73 * 64, 32] (shared with Stage 2!)
constexpr uint32_t C_BVEC      = 6;   // bf16 RM [36 * 72, 32] (shared with Stage 2!)
constexpr uint32_t C_BSTEP     = 7;   // bf16 RM [MAX_STEPS * 64, 32] (runtime per-step fused bias!)
constexpr uint32_t C_BTOUT     = 8;   // bf16 RM [64, 32] (action_time_mlp_out.bias)
constexpr uint32_t C_BOOTW     = 9;   // bf16 TILE [32 * 4 * 32, 32] (Owner: [w_act_in(2), w_act_out(2)])
constexpr uint32_t C_BOUT      = 10;  // fp32 TILE [32, 32] (b_act_out_folded)
constexpr uint32_t C_NOISE     = 11;  // fp32 TILE [32, 32]
constexpr uint32_t C_OUT       = 12;  // fp32 TILE [32, 32]
constexpr uint32_t C_CTRL      = 13;  // uint32 RM [16] (64B: [num_steps, dt_bits])
constexpr uint32_t C_CONST     = 14;  // bf16 TILE [32, 5 * 32] (shared with Stage 2!)
constexpr uint32_t C_WTIME_OUT = 15;  // 8-bank bfp8 action_time_mlp_out arena
constexpr uint32_t C_WL0       = 16;  // 16..51: 36 SHARED 8-bank bfp8 layer arenas (EXACT SAME AS STAGE 2!)
// Hub coordinates & multicast rectangles (52..85):
constexpr uint32_t C_H0_X      = 52;
constexpr uint32_t C_H0_Y      = 53;
constexpr uint32_t C_H1_X      = 54;
constexpr uint32_t C_H1_Y      = 55;
constexpr uint32_t C_H2_X      = 56;
constexpr uint32_t C_H2_Y      = 57;
constexpr uint32_t C_ROWN_X0   = 58;  // 58..62: (x0,y0,x1,y1,ndst) for y=0..3 (R_OWNER rect!)
constexpr uint32_t C_RQKV_X0   = 63;  // 63..67: (x0,y0,x1,y1,ndst) for y=0..1 (R_QKV rect!)
constexpr uint32_t C_R88_X0    = 68;  // 68..72: (x0,y0,x1,y1,ndst) for y=0..7 (R_ALL88 rect!)
constexpr uint32_t C_QG0_X0    = 73;  // 73..77: (x0,y0,x1,y1,ndst) for g=0 Q cores!
constexpr uint32_t C_QG1_X0    = 78;  // 78..82: (x0,y0,x1,y1,ndst) for g=1 Q cores!
constexpr uint32_t C_RALL_X0   = 83;  // 83..87: (x0,y0,x1,y1,ndst) for all NCORES-1!
constexpr uint32_t C_N         = 88;

}  // namespace ed
