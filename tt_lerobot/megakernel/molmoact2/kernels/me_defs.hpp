// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (MOLMO_EXPERT) persistent megakernel — Zero-Barrier 4-Band Disjoint Linked Multi-Hub
// + Fused Distributed L1 bfp8 KV Cache (ZERO KC/VC DRAM writes or reads across all N steps!)
// + Continuous Depth-4 trid 128-tile Weight Ring + Compact 1-Row L1 VEC/MOD + 1-Hop 128B Transposed Stats!
//
// Grid geometry (works on both 11x10 and 12x10):
//   - Band 0 (wid  0..23): (0,0)..(7,2)  [8x3]  -> Residual Owners (n = 3*x + y), PreCtx lines 0..2, CROSS_ATTN 3-way split-K
//   - Band 1 (wid 24..47): (0,3)..(7,5)  [8x3]  -> Self-Attn Q (leaders at y=3), PreCtx lines 3..5
//   - Band 2 (wid 48..71): (0,6)..(7,8)  [8x3]  -> Self-Attn K (leaders at y=6), PreCtx lines 6..8
//   - Band 3 (wid 72..95): (8,0)..(10,7) [3x8]  -> Self-Attn V, PreCtx lines 9..11 (vertical cols 8..10)
//   - Row 9 Dedicated Hubs (100% disjoint from Bands 0..3 & (0,0)..(10,8)):
//       HUB0 (NCOL-1, 9) = wid 96: Band 0 + global XN + RSTD + K_OUT + Euler x_t
//       HUB1 (NCOL-2, 9) = wid 97: Band 1
//       HUB2 (NCOL-3, 9) = wid 98: Band 2
//       HUB3 (NCOL-4, 9) = wid 99: Band 3
#pragma once
#include <cstdint>
#include "molmo_common.hpp"

#ifndef MOLMO_NCOL
#define MOLMO_NCOL 11
#endif

namespace me {

constexpr uint32_t NCOL = MOLMO_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "MOLMO_EXPERT runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

constexpr uint32_t WID_HUB0 = 96;
constexpr uint32_t WID_HUB1 = 97;
constexpr uint32_t WID_HUB2 = 98;
constexpr uint32_t WID_HUB3 = 99;
constexpr uint32_t WID_IDLE = 0xFF;

// ------------------------------------------------------------------ MolmoAct2 Action Expert constants (tiles)
constexpr uint32_t V_NKV = 32;      // VLM K/V dim 1024 / 32
constexpr uint32_t E_D = 24;        // 768 / 32
constexpr uint32_t E_HEADS = 8;     // 8 MHA heads
constexpr uint32_t E_HD = 3;        // head_dim 96 / 32 (exact!)
constexpr uint32_t E_NATT = 24;     // 8 * 3
constexpr uint32_t E_I = 96;        // MLP 3072 / 32
constexpr uint32_t E_L = 36;        // 36 layers
constexpr uint32_t MAX_STEPS = 16;

// Continuous weight ring geometry: 20 slots x 8 tiles = 160 bfp8 tiles (174,080 B, >1.4 layers!)
constexpr uint32_t WP_TILES = 8;
constexpr uint32_t WP_BYTES = WP_TILES * molmo::T8;        // 8,704 B
constexpr uint32_t W_RING_PAGES = 20;
constexpr uint32_t W_RING_TILES = W_RING_PAGES * WP_TILES; // 160 tiles = 174,080 B
constexpr uint32_t W_TRID_DEPTH = 8;                       // depth-8 trid (trids 1..8)

// Compact 1-row (64 B = 32 bf16) bias VEC slots per core (loaded ONCE at boot!)
//   Band 0 (wid 0..23):  [b_so, b_cq, b_co, b_up, b_gate, b_down] per layer + slot 216 = b_act_in
//   Bands 1..3 (24..95): [b_sqkv, -, -, b_up, b_gate, -] per layer
//   HUB0 (wid 96):       slot 0 = b_act_out
constexpr uint32_t VS_SO_QKV = 0;  // b_so (Band 0) / b_sqkv (Bands 1..3)
constexpr uint32_t VS_CQ = 1;      // b_cq (Band 0)
constexpr uint32_t VS_CO = 2;      // b_co (Band 0)
constexpr uint32_t VS_UP = 3;      // b_up (all 96 workers)
constexpr uint32_t VS_GATE = 4;    // b_gate (all 96 workers)
constexpr uint32_t VS_DOWN = 5;    // b_down (Band 0)
constexpr uint32_t VS_PER_L = 6;
constexpr uint32_t VS_ACT_IN = E_L * VS_PER_L;  // slot 216
constexpr uint32_t VEC_SLOTS = 256;
constexpr uint32_t VEC_BYTES = VEC_SLOTS * 64;  // 16,384 B

// Per-step compact MOD_TAB on Band 0: 36 * 9 + 2 = 326 vectors x 64 B = 20,864 B
constexpr uint32_t MOD_VECS_PER_STEP = E_L * 9 + 2;  // 326
constexpr uint32_t SM_BYTES = MOD_VECS_PER_STEP * 64; // 20,864 B
constexpr uint32_t VECL1_BYTES = VEC_BYTES + 21504;   // 37,888 B (64B aligned)

// Direct bank-striped region offsets inside C_WCTX (bf16, 8 items x 96 tiles each -> 1 item per bank!)
constexpr uint32_t OFF_CTX_K = 0;
constexpr uint32_t OFF_CTX_V = 96 * molmo::T16;  // 196,608 B

// ------------------------------------------------------------------ Circular Buffers (0..28 < 32!)
// Dynamic / re-pointed CBs (point into CB_BIG or CB_ACT):
constexpr uint32_t CB_W16    = 0;   // bf16 (BRISC->TRISC0: PreCtx W_ctx, W_act_in, W_act_out, ACT_MASK)
constexpr uint32_t CB_S16    = 1;   // bf16 (BRISC->TRISC0: zero-init row-0 staging for CST_E0!)
constexpr uint32_t CB_PART   = 2;   // fp32 UnpackToDestFp32 (BRISC->TRISC0: partials & peer l1/l2)
constexpr uint32_t CB_STAT   = 3;   // fp32 Default FPU (BRISC->TRISC0: PreCtx 8-tile sq & HUB0 1-tile stat)
constexpr uint32_t CB_MR     = 4;   // fp32 UnpackToDestFp32 (BRISC->TRISC0: HUB0 rstd & boot NOISE)
constexpr uint32_t CB_KV     = 5;   // bfp8 (BRISC->TRISC0: CROSS_ATTN K|V chunk & DOWN bfp8 H slice!)
constexpr uint32_t CB_Q_PEER = 6;   // bf16 (BRISC->TRISC0: PreCtx IN0, x_t, peer Q/K/V, peer [O1,O2,m1,m2])
constexpr uint32_t CB_O16    = 7;   // bf16 (TRISC2->BRISC)
constexpr uint32_t CB_O8     = 8;   // bfp8 (TRISC2->BRISC: GU bfp8 H)
constexpr uint32_t CB_O32    = 9;   // fp32 (TRISC2->BRISC)
constexpr uint32_t CB_Q      = 10;  // bf16 (TRISC2->TRISC0: local Q/K_raw, PreCtx raw, CROSS_ATTN O0)
constexpr uint32_t CB_SS     = 11;  // bf16 (TRISC2->TRISC0: attn scores / P)
constexpr uint32_t CB_M      = 12;  // bf16 (TRISC2->TRISC0: local chunk m)
constexpr uint32_t CB_PL     = 13;  // fp32 UnpackToDestFp32 (TRISC2->TRISC0: local chunk l)
constexpr uint32_t CB_D      = 14;  // bf16 (TRISC2->TRISC0: col-0 merge weights)
constexpr uint32_t CB_PF     = 15;  // fp32 Default FPU (TRISC2->TRISC0: x_new^2 & local Q/K sum_sq)
constexpr uint32_t CB_SCR    = 16;  // fp32 Default FPU (TRISC2->TRISC0: local rstd scratch)
// Static permanent CBs (17..28):
constexpr uint32_t CB_BIG    = 17;  // raw 430,080 B scratch container (Phase 1 PreCtx -> Phase 2!)
constexpr uint32_t CB_KV_L1  = 18;  // bfp8 3 * 6 * PT tiles: permanent distributed L1 KV cache!
constexpr uint32_t CB_W8     = 19;  // bfp8 128 tiles (139,264 B): continuous depth-4 weight ring!
constexpr uint32_t CB_XN     = 20;  // bfp8 24 tiles (26,112 B): HUB0-multicast normalized x (2x less NoC!)
constexpr uint32_t CB_ACT    = 21;  // bfp8 24 tiles (26,112 B): band-local CTX[8] or H[24] (2x less NoC!)
constexpr uint32_t CB_XRES   = 22;  // fp32 1 tile UnpackToDestFp32: Band 0 residual / HUB0 Euler x_t
constexpr uint32_t CB_ROPE96 = 23;  // bf16 15 tiles: resident [cos(3) | sin(3) | P_ROT96(9)]
constexpr uint32_t CB_MSK    = 24;  // bf16 (PT + 1) tiles: resident [PMASK(0..PT-1) | SMASK(PT)]
constexpr uint32_t CB_CONST  = 25;  // bf16 4 tiles: resident [ONES, IDENT, ZERO, E0]
constexpr uint32_t CB_VECL1  = 26;  // raw 37,888 B: compact VEC (0..16384) + step_mod (16384..37248)
constexpr uint32_t CB_CTRL   = 27;  // raw 64 B: [num_steps, dt_bits]
constexpr uint32_t CB_SYNC   = 28;  // raw 1024 B: sync words + wid_xy (256 B) + ctrl_sync (64 B)
constexpr uint32_t N_CBS     = 29;

constexpr uint32_t BIG_BYTES     = 507904;  // 496 KiB (supports 2-row ping-pong PreCtx!)
constexpr uint32_t CTRL_BYTES    = 64;
constexpr uint32_t STRIDE        = 16;
constexpr uint32_t WIDXY_OFF     = 32 * STRIDE;  // 512..768: uint8 wx[0..127], wy[0..127]
constexpr uint32_t CTRL_SYNC_OFF = 768;          // 768..832: 64B ctrl from NCRISC
constexpr uint32_t STAT_FLG_OFF  = 832;          // 832..1216: 24 x 16B per-sender stat flags (HUB0, 16B-aligned!)
constexpr uint32_t GATH_FLG_OFF  = 1216;         // 1216..1600: 24 x 16B per-sender XN/H gather flags (HUB0..3)
constexpr uint32_t CTX_FLG_OFF   = 1600;         // 1600..1728: 8 x 16B per-head CTX gather flags (HUB0..3)
constexpr uint32_t SYNC_BYTES    = 1792;
// Worker-only 16B-aligned flag offsets inside 832..1216 (disjoint from HUB0's STAT_FLG_OFF!):
constexpr uint32_t WFLG_PART     = 832;          // 3 x 16B (832..880): partial slots 0..2
constexpr uint32_t WFLG_QK       = 880;          // 2 x 16B (880..912): Q/K peer d=1,2
constexpr uint32_t WFLG_SAKV     = 912;          // 4 x 16B (912..976): SELF_ATTN K(0) + V(1..3)
constexpr uint32_t WFLG_CAQ      = 976;          // 1 x 16B (976..992): CROSS_ATTN Q from d=0
constexpr uint32_t WFLG_CAMRG    = 992;          // 2 x 16B (992..1024): CROSS_ATTN merge d=1,2

// ------------------------------------------------------------------ Offsets inside CB_BIG (507,904 B)
// Phase 1 (2-Row Ping-Pong PreCtx — disjoint from Phase 2, which begins AFTER single boot barrier!):
constexpr uint32_t B_P_W    = 0;        // 96 * 2048 = 196,608 (resident W_ctx_k or W_ctx_v for head h)
constexpr uint32_t B_P_IN0  = 196608;   // 2 * 2 * 32 * 1088 = 139,264 (ping-pong 2-row bfp8 K_ALL/V_ALL)
constexpr uint32_t B_P_SQ   = 335872;   // 2 * 16 * 4096 = 131,072 (ping-pong 8-core x 2-row sum_sq exchange)
constexpr uint32_t B_P_Q    = 466944;   // 6 * 2048 = 12,288 (2 rows x raw[0..2] / K_ctxnorm[0..2])
constexpr uint32_t B_P_PF   = 479232;   // 2 * 4096 = 8,192 (2-row k_norm sum_sq)
constexpr uint32_t B_P_SCR  = 487424;   // 2 * 4096 = 8,192 (2-row rstd_768 / rstd_96)
// End of Phase 1: 495,616 <= 507,904!

// Phase 2 (Denoising — reuses CB_BIG after Phase 1 barrier!):
constexpr uint32_t B_S16     = 0;       // 4 * 2048 = 8,192 (PERMANENTLY zeroed rows 1..31 after PreCtx!)
constexpr uint32_t B_MR      = 8192;    // 1 * 4096 = 4,096 (HUB0 rstd / boot NOISE)
constexpr uint32_t B_PF      = 12288;   // 2 * 4096 = 8,192 (x_new^2 & Q/K local sum_sq)
constexpr uint32_t B_PART    = 20480;   // 3 * 4096 = 12,288 (kg=1,2,3 partials & CROSS_ATTN peer l1,l2)
constexpr uint32_t B_O32     = 32768;   // 2 * 4096 = 8,192
constexpr uint32_t B_O16     = 40960;   // 4 * 2048 = 8,192 (also B_O8 = 1*1088)
constexpr uint32_t B_Q       = 49152;   // 3 * 2048 = 6,144 (local Q / K_raw / CROSS_ATTN O0)
constexpr uint32_t B_PEER_K  = 55296;   // 3 * 2048 = 6,144 (SELF_ATTN K[0..2] from Band 2 leader)
constexpr uint32_t B_PEER_V  = 61440;   // 3 * 2048 = 6,144 (SELF_ATTN V[0..2] from Band 3)
constexpr uint32_t B_PEER_CA = 55296;   // 8 * 2048 = 16,384 (CROSS_ATTN peer [O1(3), O2(3), m1(1), m2(1)], Band 0!)
constexpr uint32_t B_HEAD    = 71680;   // 3 * 2048 = 6,144 (SELF_QKV / CROSS_Q raw[0..2] & norm[0..2])
constexpr uint32_t B_KV      = 77824;   // 42 * 1088 = 45,696 (<=7 tiles K + <=7 tiles V in bfp8!)
constexpr uint32_t B_SS      = 124928;  // 8 * 2048 = 16,384
constexpr uint32_t B_M       = 141312;  // 1 * 2048 = 2,048 (local chunk m)
constexpr uint32_t B_PL      = 143360;  // 1 * 4096 = 4,096 (local chunk l)
constexpr uint32_t B_D       = 147456;  // 3 * 2048 = 6,144 (col-0 merge weights)
constexpr uint32_t B_SCR     = 155648;  // 2 * 4096 = 8,192 (local rstd)
constexpr uint32_t B_WIN     = 163840;  // 24 * 2048 = 49,152 (W_act_in[1] on Band 0 / W_act_out[24] on HUB0!)
constexpr uint32_t B_AMASK   = 212992;  // 1 * 2048 = 2,048 (ACT_MASK on HUB0)
constexpr uint32_t B_H_STAT  = 217088;  // 1 * 4096 = 4,096 (HUB0 24x128B transposed stats, zeroed at boot!)
constexpr uint32_t B_XT16    = 221184;  // 1 * 2048 = 2,048 (x_t bf16 broadcast to Band 0)
// End of Phase 2: 223,232 <= 430,080!

// ------------------------------------------------------------------ Sync words (0..31 at CB_SYNC base)
constexpr uint32_t S_GO       = 0;
constexpr uint32_t S_BOOT     = 1;
constexpr uint32_t S_P_IN     = 2;   // PreCtx 1D line K_ALL/V_ALL arrival
constexpr uint32_t S_P_SQ     = 3;   // PreCtx 1D line sum_sq arrival
constexpr uint32_t S_SRC_GO   = 4;
constexpr uint32_t S_SRC_MR   = 5;
constexpr uint32_t S_SRC_BC   = 6;
constexpr uint32_t S_STAT     = 7;   // HUB0: 24 x 128B stat arrivals
constexpr uint32_t S_MR       = 8;   // Band 0: rstd ready from HUB0
constexpr uint32_t S_GATH     = 9;   // HUB0..3: gather counter (XN / CTX / H)
constexpr uint32_t S_XN_RDY   = 10;  // All 96 workers: CB_XN ready from HUB0
constexpr uint32_t S_ACT_RDY  = 11;  // Per-band: CTX ready from HUB0..3
constexpr uint32_t S_H_RDY    = 12;  // Per-band: H ready from HUB0..3
constexpr uint32_t S_XT_RDY   = 13;  // Band 0: x_t ready from HUB0
constexpr uint32_t S_PART     = 14;  // Band 0: O/Q/DOWN partial arrivals
constexpr uint32_t S_QK_PEER  = 15;  // Q/K leader: d=1,2 peer arrivals
constexpr uint32_t S_SA_KV    = 16;  // Band 1 Q-leader: K(1) + V(3) = 4 arrivals
constexpr uint32_t S_CA_Q     = 17;  // Band 0 y=1,2: normalized Q[0..2] from y=0
constexpr uint32_t S_CA_MRG   = 18;  // Band 0 y=0: chunk 1,2 merge arrivals
constexpr uint32_t S_SRC_U    = 19;  // Unicast flag source word (same VC as data -> ZERO write_barrier!)

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_PT      = 0;   // prefix row tiles (16, 18, 20)
constexpr uint32_t CT_MAX_PT  = 1;   // max PT across buckets (stride in K_ALL/V_ALL)
constexpr uint32_t CT_EPS_E   = 2;   // f32_bits(1e-6)
constexpr uint32_t CT_INV_ED  = 3;   // f32_bits(1.0 / 768.0)
constexpr uint32_t CT_INV_HD  = 4;   // f32_bits(1.0 / 96.0)
constexpr uint32_t CT_Q_SCALE = 5;   // f32_bits(1.0 / sqrt(96.0))
constexpr uint32_t CT_ACC     = 6;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X       = 0;
constexpr uint32_t R_Y       = 1;
constexpr uint32_t R_LIN     = 2;
constexpr uint32_t R_WID     = 3;    // 0..95 worker, 96..99 HUB0..3, 0xFF spare
constexpr uint32_t R_GX0     = 4;
constexpr uint32_t R_GY0     = 5;
constexpr uint32_t R_GX1     = 6;
constexpr uint32_t R_GY1     = 7;
constexpr uint32_t R_W_OFF   = 8;    // byte offset in bank (wid % 8) of C_WE_ALL
constexpr uint32_t R_W_PAGES = 9;    // 432 (Band 0) or 504 (Bands 1..3)
constexpr uint32_t R_NOCX0   = 10;   // 10..10+NCOL-1
constexpr uint32_t R_NOCY0   = 10 + NCOL;  // physical NoC Y for logical rows 0..9
constexpr uint32_t R_N       = 10 + NCOL + GRID_Y;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_CTRL     = 0;   // uint32 [1, 16] ROW_MAJOR (64 B: [0]=num_steps, [1]=dt_bits)
constexpr uint32_t C_NOISE    = 1;   // fp32 [32, 32] TILE
constexpr uint32_t C_OUT      = 2;   // fp32 [32, 32] TILE
constexpr uint32_t C_K_ALL    = 3;   // bf16 [36 * MAX_PT * 32, 1024] TILE (from MOLMO_PREFIX)
constexpr uint32_t C_V_ALL    = 4;   // bf16 [36 * MAX_PT * 32, 1024] TILE (from MOLMO_PREFIX)
constexpr uint32_t C_PMASK    = 5;   // bf16 [32, PT * 32] TILE
constexpr uint32_t C_SMASK    = 6;   // bf16 [32, 32] TILE
constexpr uint32_t C_ACT_MASK = 7;   // bf16 [32, 32] TILE
constexpr uint32_t C_ROPE96   = 8;   // bf16 [15 * 32, 32] TILE ([cos(3)|sin(3)|P_ROT96(9)])
constexpr uint32_t C_MOD_TAB  = 9;   // bf16 [MAX_STEPS * 24, 326 * 32] ROW_MAJOR (20,864 B/page!)
constexpr uint32_t C_VEC      = 10;  // bf16 [97, 256 * 32] ROW_MAJOR (16,384 B/page!)
constexpr uint32_t C_CONST    = 11;  // bf16 [32, 4 * 32] TILE ([ONES, IDENT, ZERO, E0])
constexpr uint32_t C_WIDXY    = 12;  // uint32 [1, 64] ROW_MAJOR (256 B wid->noc_xy table)
constexpr uint32_t C_WCTX     = 13;  // bf16 8-bank arena ([W_ctx_k(8x96) | W_ctx_v(8x96)])
constexpr uint32_t C_WIN      = 14;  // bf16 [24 * 32, 32] TILE (W_act_in)
constexpr uint32_t C_WOUT     = 15;  // bf16 [24 * 32, 32] TILE (W_act_out)
constexpr uint32_t C_WE_ALL   = 16;  // bfp8 8-bank arena (ALL 36 layers, bank = wid % 8!)
constexpr uint32_t N_COMMON   = 17;

// Helper: 3-way split-K chunk start & count for PT in {16, 18, 20} (all chunks <= 7 tiles!)
constexpr uint32_t ca_n(uint32_t pt, uint32_t chunk) {
    return (chunk == 0) ? ((pt + 2) / 3) : ((chunk == 1) ? ((pt + 1) / 3) : (pt / 3));
}
constexpr uint32_t ca_t0(uint32_t pt, uint32_t chunk) {
    return (chunk == 0) ? 0u : ((chunk == 1) ? ((pt + 2) / 3) : (((pt + 2) / 3) + ((pt + 1) / 3)));
}

// Helper: KV cache owner wid for (layer l in 0..35, head h in 0..7)
FORCE_INLINE constexpr uint32_t kv_owner_wid(uint32_t l, uint32_t h) {
    const uint32_t grp = l / 3;
    return (grp / 3) * 24 + h * 3 + (grp % 3);
}

}  // namespace me
