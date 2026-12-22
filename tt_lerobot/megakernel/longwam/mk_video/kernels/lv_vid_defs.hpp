// SPDX-License-Identifier: Apache-2.0
//
// Stages 2 & 3 (LW_CLEAN_PREFILL & LW_VIDEO_IMAGINE) unified persistent megakernel on 11x10 = 110 Blackhole cores:
//   - LW_CLEAN_PREFILL (LW_IS_IMAGINE == 0):
//       Proprio(8->4096) + Context[129,4096] + Video/Action text_embedder + 30L Video Cross-KV +
//       30L Action Cross-KV + 30L Clean Causal Video DiT (4 frames = 392 tokens, M_T = 13 via 2-row packing on y=0..6!)
//   - LW_VIDEO_IMAGINE (LW_IS_IMAGINE == 1):
//       Runtime imagine_steps (0..8) Euler denoising loop on Future 2 frames (196 tokens, M_T = 7 on y=0..6) +
//       final imagine_sigma KV cache pass writing K_v_all/V_v_all slots 13..19!
// Both stages share ONE 4.61 GB 30-layer bfp8 Video DiT weight arena and ONE set of sealed persistent KV caches!
#pragma once
#include <cstdint>
#include "../../lw_common.hpp"

#ifndef LW_NCOL
#define LW_NCOL 11
#endif
#ifndef LW_IS_IMAGINE
#define LW_IS_IMAGINE 0
#endif

namespace lvv {

constexpr uint32_t NCOL = LW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "LW_VIDEO runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t IF1_Y = 7;       // secondary input feeders for row r1 = x + 7 (m_t == 13, x in 0..5)
constexpr uint32_t WF_Y = 8;        // 11 weight feeders: (0..NCOL-1, 8)
constexpr uint32_t IF0_Y = 9;       // primary input feeders: (0..min(m_t,7)-1, 9)
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

constexpr uint32_t PIECE = 16;
constexpr uint32_t W_SLOTS = 4;
constexpr uint32_t IN0_SLOTS = 2;   // 2 streaming slots of up to 2*16=32 tiles for Case B (FFN.2)
constexpr uint32_t V_LAYERS = 30;
constexpr uint32_t V_DT = 96;
constexpr uint32_t V_FT = 448;
constexpr uint32_t V_PT = 6;
constexpr uint32_t CLEAN_MT = 13;
constexpr uint32_t FUTURE_MT = 7;
constexpr uint32_t TOTAL_KV_MT = 20;
constexpr uint32_t CTX_MT = 5;
constexpr uint32_t MOD_STEP_STRIDE = 30 * 6 + 2;  // 182 vectors of 96 tiles per imagine step!

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE = 0;
constexpr uint32_t OP_COPY_CTX = 1;  // copy text [4, 128] -> ctx[0..3]
constexpr uint32_t OP_MM = 2;        // Case A (K_t <= 128) or Case B (K_t == 448), supports m_t up to 13 (r_cnt in {1,2})!
constexpr uint32_t OP_NORM = 3;      // LayerNorm(3072) + mod/affine OR WanRMSNorm(3072) + optional 3D RoPE
constexpr uint32_t OP_ATTN = 4;      // 24-head exact 1-pass fp32-softmax SDPA (KV_MT in {5, 13, 20})
constexpr uint32_t OP_CAST_16_32 = 5;// convert bf16 [m_t, n_t] -> fp32 [m_t, n_t] (B_CTOK -> B_XV)
constexpr uint32_t OP_CAST_32_16 = 6;// convert fp32 [m_t, n_t] -> bf16 [m_t, n_t] (B_XT -> B_XT16)
constexpr uint32_t OP_COPY_32 = 7;   // copy fp32 [m_t, n_t] (B_FNOISE -> B_XT)

// OP_MM flags (bitmask)
constexpr uint32_t MF_LARGEK = 1;
constexpr uint32_t MF_WBF16 = 2;
constexpr uint32_t MF_GELU = 4;
constexpr uint32_t MF_RES_ADD = 8;
constexpr uint32_t MF_RES_GATE = 16;
constexpr uint32_t MF_HAS_BIAS = 32;
constexpr uint32_t MF_OUT_FP32 = 64;     // write fp32 output directly (no residual read — for patch_embedding!)
constexpr uint32_t MF_EULER = 128;       // fp32 Euler update: dst = dst + delta * (mm + bias) (delta in op.aux2!)
constexpr uint32_t MF_STEPMOD_GATE = 256;// read gate vector (vec1_off) from C_STEPMOD instead of C_VEC!

// OP_NORM flags (bitmask)
constexpr uint32_t NF_RMS = 1;
constexpr uint32_t NF_ROPE = 2;
constexpr uint32_t NF_IN_FP32 = 4;
constexpr uint32_t NF_AFFINE = 8;
constexpr uint32_t NF_STEPMOD = 16;      // read vec0_off & vec1_off from C_STEPMOD instead of C_VEC!
constexpr uint32_t NF_ROPE_FUT = 32;     // use C_ROPE_FUT instead of C_ROPE_CLEAN!

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF21)
constexpr uint32_t B_CTOK = 0;       // [13*32, 3072] bf16 input clean tokens from Stage 1
constexpr uint32_t B_TEXT = 1;       // [4*32, 4096]  bf16 UMT5 host embeddings
constexpr uint32_t B_STATE = 2;      // [32, 32]      bf16 normalized proprio state
constexpr uint32_t B_FNOISE = 3;     // [7*32, 192]   fp32 input future noise tokens (Stage 3)
constexpr uint32_t B_XT = 4;         // [7*32, 192]   fp32 running future Euler state (Stage 3)
constexpr uint32_t B_XT16 = 5;       // [7*32, 192]   bf16 cast of B_XT (Stage 3)
constexpr uint32_t B_CTX = 6;        // [5*32, 4096]  bf16
constexpr uint32_t B_VCTX = 7;       // [5*32, 3072]  bf16
constexpr uint32_t B_ACTX = 8;       // [5*32, 1024]  bf16
constexpr uint32_t B_XV = 9;         // [13*32, 3072] fp32 video residual stream
constexpr uint32_t B_XNV = 10;       // [13*32, 3072] bf16 normalized video tokens
constexpr uint32_t B_QV = 11;        // [13*32, 3072] bf16 Q scratch
constexpr uint32_t B_KTMP = 12;      // [13*32, 3072] bf16 K scratch (pre-norm/rope)
constexpr uint32_t B_CTXV = 13;      // [13*32, 3072] bf16 attention output scratch
constexpr uint32_t B_HV = 14;        // [13*32, 14336]bf16 FFN hidden scratch
constexpr uint32_t B_TBUF = 15;      // [5*32, 3072]  bf16 temp scratch
constexpr uint32_t B_KV_ALL = 16;    // [30*20*32, 3072] bf16 Video self-attn K cache (0..12 clean, 13..19 future)
constexpr uint32_t B_VV_ALL = 17;    // [30*20*32, 3072] bf16 Video self-attn V cache
constexpr uint32_t B_KVC_ALL = 18;   // [30*5*32, 3072]  bf16 Video cross-attn K cache
constexpr uint32_t B_VVC_ALL = 19;   // [30*5*32, 3072]  bf16 Video cross-attn V cache
constexpr uint32_t B_KAC_ALL = 20;   // [30*5*32, 3072]  bf16 Action cross-attn K cache
constexpr uint32_t B_VAC_ALL = 21;   // [30*5*32, 3072]  bf16 Action cross-attn V cache

// Op descriptor record: 32 uint32 words = 128 bytes (exact 64B Blackhole DRAM alignment!)
struct VidOp {
    uint32_t kind;
    uint32_t flags;
    uint32_t m_t;        // row tiles: 1, 5, 7, 13
    uint32_t k_t;        // K tiles: 1, 6, 32, 96, 128, 448 (or KV_MT for OP_ATTN)
    uint32_t n_t;        // N tiles: 6, 32, 96, 128, 192, 288, 448
    uint32_t src_buf;
    uint32_t dst0_buf;
    uint32_t dst1_buf;
    uint32_t dst2_buf;
    uint32_t dst0_r0;
    uint32_t dst1_r0;
    uint32_t dst2_r0;
    uint32_t split_nt;
    uint32_t w_arena_id; // 0..29 = video layers, 30 = misc, 31 = vckv, 32 = ackv
    uint32_t w_off;
    uint32_t vec0_off;
    uint32_t vec1_off;
    uint32_t src_r0;
    uint32_t aux0;       // OP_ATTN: mask_mode (0=cross, 1=clean, 2=future); OP_NORM: n_groups (8, 12, 16)
    uint32_t aux1;       // OP_NORM: tiles_per_group (12, 8, 6)
    uint32_t aux2;       // OP_MM MF_EULER: f32_bits(delta); OP_ATTN: future kv_r0 offset
    uint32_t pad[11];
};
static_assert(sizeof(VidOp) == 128, "VidOp must be 128 bytes");

// Fixed byte offsets inside each video layer's 8-bank bfp8 arena (identical across all 30 layers!):
//   Reg 0: sa_qkv [3072, 9216]  -> n_pairs=144, nq=6  -> 864 pages -> 108 slots * 32t * 1088 = 3,760,128 B
//   Reg 1: sa_o   [3072, 3072]  -> n_pairs=48,  nq=6  -> 288 pages ->  36 slots * 32t * 1088 = 1,253,376 B
//   Reg 2: ca_q   [3072, 3072]  -> n_pairs=48,  nq=6  -> 288 pages ->  36 slots * 32t * 1088 = 1,253,376 B
//   Reg 3: ca_o   [3072, 3072]  -> n_pairs=48,  nq=6  -> 288 pages ->  36 slots * 32t * 1088 = 1,253,376 B
//   Reg 4: ffn0   [3072, 14336] -> n_pairs=224, nq=6  -> 1344 pages-> 168 slots * 32t * 1088 = 5,849,088 B
//   Reg 5: ffn2   [14336, 3072] -> n_pairs=48,  nq=28 -> 1344 pages-> 168 slots * 32t * 1088 = 5,849,088 B
constexpr uint32_t PB8 = 2 * PIECE * lw::T8;  // 32 * 1088 = 34,816 B
constexpr uint32_t LOFF_SA_QKV = 0;
constexpr uint32_t LOFF_SA_O   = LOFF_SA_QKV + 108 * PB8;
constexpr uint32_t LOFF_CA_Q   = LOFF_SA_O   + 36 * PB8;
constexpr uint32_t LOFF_CA_O   = LOFF_CA_Q   + 36 * PB8;
constexpr uint32_t LOFF_FFN0   = LOFF_CA_O   + 36 * PB8;
constexpr uint32_t LOFF_FFN2   = LOFF_FFN0   + 168 * PB8;

// Stage 3 per-layer VEC offsets inside C_VEC (packed in uniform stride starting at CT_VBASE_IMG!):
//   0..287   : sa_qkv_b (288)
//   288..383 : sa_norm_q (96)
//   384..479 : sa_norm_k (96)
//   480..575 : sa_o_b (96)
//   576..671 : norm2_w (96)
//   672..767 : norm2_b (96)
//   768..863 : ca_q_b (96)
//   864..959 : ca_norm_q (96)
//   960..1055: ca_o_b (96)
//  1056..1503: ffn0_b (448)
//  1504..1599: ffn2_b (96)
constexpr uint32_t IV_SA_QKV_B = 0;
constexpr uint32_t IV_SA_NQ    = 288;
constexpr uint32_t IV_SA_NK    = 384;
constexpr uint32_t IV_SA_O_B   = 480;
constexpr uint32_t IV_N2_W     = 576;
constexpr uint32_t IV_N2_B     = 672;
constexpr uint32_t IV_CA_Q_B   = 768;
constexpr uint32_t IV_CA_NQ    = 864;
constexpr uint32_t IV_CA_O_B   = 960;
constexpr uint32_t IV_FF0_B    = 1056;
constexpr uint32_t IV_FF2_B    = 1504;
constexpr uint32_t IV_STRIDE   = 1600;

// ------------------------------------------------------------------ Circular Buffers (0..24)
constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_W8 = 1;
constexpr uint32_t CB_W16 = 2;
constexpr uint32_t CB_S16 = 3;
constexpr uint32_t CB_S32 = 4;
constexpr uint32_t CB_PART = 5;
constexpr uint32_t CB_O16 = 6;
constexpr uint32_t CB_O32 = 7;
constexpr uint32_t CB_X32 = 8;
constexpr uint32_t CB_X16 = 9;
constexpr uint32_t CB_STAT = 10;
constexpr uint32_t CB_TOT = 11;
constexpr uint32_t CB_MR = 12;
constexpr uint32_t CB_Q = 13;
constexpr uint32_t CB_K = 14;
constexpr uint32_t CB_V = 15;
constexpr uint32_t CB_SC = 16;
constexpr uint32_t CB_M = 17;
constexpr uint32_t CB_MF = 18;
constexpr uint32_t CB_PF = 19;
constexpr uint32_t CB_MSK = 20;
// Static CBs:
constexpr uint32_t CB_CONST = 21;
constexpr uint32_t CB_OPD = 22;    // raw [128 B] x 4 slots
constexpr uint32_t CB_SYNC = 23;   // raw [2048 B] sync words + core_xy (256 B) + cur VidOp (128 B) + CTRL (128 B)
constexpr uint32_t CB_ARENA = 24;  // raw 765,952 B (11 * 69,632 B — exact multiple of 1088 and 4096!)
constexpr uint32_t N_CBS = 25;

constexpr uint32_t ARENA_BYTES = 765952;  // 748 KB = 704*1088 = 374*2048 = 187*4096!
constexpr uint32_t OPD_BYTES = 128;
constexpr uint32_t STRIDE = 16;

// Sync words (0..63 -> 1024 B):
constexpr uint32_t S_GO = 0;
constexpr uint32_t S_ARR = 1;
constexpr uint32_t S_NCDONE = 2;
constexpr uint32_t S_BRDONE = 3;
constexpr uint32_t S_W_VAL = 4;
constexpr uint32_t S_I0_VAL = 5;
constexpr uint32_t S_I1_VAL = 6;
constexpr uint32_t S_SRC_GO = 7;
constexpr uint32_t S_SRC_W = 8;
constexpr uint32_t S_SRC_I0 = 9;
constexpr uint32_t S_SRC_I1 = 10;
constexpr uint32_t S_NR_ARR = 11;
constexpr uint32_t S_NR_RDY = 12;
constexpr uint32_t S_W_RDY0 = 16;   // 16..22: 7 compute rows (0..6)
constexpr uint32_t S_I0_RDY0 = 24;  // 24..35: 12 compute cols
constexpr uint32_t S_I1_RDY0 = 40;  // 40..51: 12 compute cols
constexpr uint32_t COREXY_OFF = 64 * STRIDE;         // 1024..1280
constexpr uint32_t CUROP_OFF = COREXY_OFF + 256;     // 1280..1408 (128 B)
constexpr uint32_t CTRL_OFF = CUROP_OFF + 128;       // 1408..1536 (128 B)
constexpr uint32_t SYNC_BYTES = 2048;

// TRISC OPD word indices (32 uint32 = 128 B):
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_KT = 2;
constexpr uint32_t OD_NP = 3;       // pairs (OP_MM) or tg (OP_NORM) or n_items (OP_ATTN/OP_CAST)
constexpr uint32_t OD_ARG0 = 4;     // r_cnt (OP_MM: 1 or 2) or is_leader (OP_NORM) or kv_mt (OP_ATTN)
constexpr uint32_t OD_ARG1 = 5;     // delta_bits (OP_MM MF_EULER) or n_groups (OP_NORM)
constexpr uint32_t OD_BASE = 6;     // cbase(CB_ARENA)
constexpr uint32_t OD_N = 7;

// ------------------------------------------------------------------ Arena layouts (all inside 765,952 B CB_ARENA!)
// 1) OP_MM Case A (K_t <= 128; if r_cnt == 2 then K_t <= 96 -> max 192 tiles = 393,216 B):
constexpr uint32_t MMA_IN0 = 0;
constexpr uint32_t MMA_W = 393216;   // up to 4*32*2048 = 262,144 B -> 655,360
constexpr uint32_t MMA_S16 = 655360; // 4 * 2048 = 8,192 B -> 663,552
constexpr uint32_t MMA_S32 = 663552; // 4 * 4096 = 16,384 B -> 679,936
constexpr uint32_t MMA_O16 = 679936; // 4 * 2048 = 8,192 B -> 688,128
constexpr uint32_t MMA_O32 = 688128; // 4 * 4096 = 16,384 B -> 704,512 <= 765,952!

// 2) OP_MM Case B (K_t == 448, r_cnt in {1, 2}, np <= 5 pairs = 10 cols, bfp8):
constexpr uint32_t MMB_IN0 = 0;       // 2 slots * 2 rows * 16 tiles = 64 * 2048 = 131,072 B
constexpr uint32_t MMB_W = 131072;    // 4 * 32 * 1088 = 139,264 B -> 270,336
constexpr uint32_t MMB_PART = 270336; // ping-pong 2 * 2 * 10 * 4096 = 163,840 B -> 434,176
constexpr uint32_t MMB_S16 = 434176;  // 20 * 2048 = 40,960 B -> 475,136
constexpr uint32_t MMB_S32 = 475136;  // 20 * 4096 = 81,920 B -> 557,056
constexpr uint32_t MMB_O32 = 557056;  // 20 * 4096 = 81,920 B -> 638,976 <= 765,952!

// 3) OP_NORM (tg <= 12, ng <= 16):
constexpr uint32_t NM_X32 = 0;        // 12 * 4096 = 49,152
constexpr uint32_t NM_X16 = 49152;    // 12 * 2048 = 24,576 -> 73,728
constexpr uint32_t NM_S16 = 73728;    // (24 + 4) * 2048 = 57,344 -> 131,072
constexpr uint32_t NM_STAT = 131072;  // 16 * 2 * 4096 = 131,072 -> 262,144
constexpr uint32_t NM_TOT = 262144;   // 2 * 4096 = 8,192 -> 270,336
constexpr uint32_t NM_MR = 270336;    // 2 * 4096 = 8,192 -> 278,528
constexpr uint32_t NM_O16 = 278528;   // 12 * 2048 = 24,576 -> 303,104
constexpr uint32_t NM_O32 = 303104;   // 2 * 4096 = 8,192 -> 311,296 <= 765,952!

// 4) OP_ATTN (KV_MT <= 20, exact 1-pass fp32 softmax):
constexpr uint32_t AT_Q = 0;          // 4 * 2048 = 8,192
constexpr uint32_t AT_K = 8192;       // 80 * 2048 = 163,840 -> 172,032
constexpr uint32_t AT_V = 172032;     // 80 * 2048 = 163,840 -> 335,872
constexpr uint32_t AT_MSK = 335872;   // 20 * 2048 = 40,960 -> 376,832
constexpr uint32_t AT_SC = 376832;    // 20 * 2048 = 40,960 -> 417,792
constexpr uint32_t AT_M = 417792;     // 1 * 2048 = 2,048 -> 419,840
constexpr uint32_t AT_MF = 419840;    // 1 * 4096 = 4,096 -> 423,936
constexpr uint32_t AT_PF = 423936;    // 20 * 4096 = 81,920 -> 505,856
constexpr uint32_t AT_O16 = 505856;   // 4 * 2048 = 8,192 -> 514,048 <= 765,952!

// 5) OP_CAST_16_32 / OP_CAST_32_16: uses NM_X16 (16t) and NM_O32 (16t) / NM_X32 (16t) and NM_O16 (16t)

FORCE_INLINE uint32_t col_np(uint32_t total_pairs, uint32_t x) {
    const uint32_t base = total_pairs / NCOL;
    const uint32_t rem = total_pairs - base * NCOL;
    return base + (x < rem ? 1 : 0);
}
FORCE_INLINE uint32_t col_p0(uint32_t total_pairs, uint32_t x) {
    const uint32_t base = total_pairs / NCOL;
    const uint32_t rem = total_pairs - base * NCOL;
    return x * base + (x < rem ? x : rem);
}

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_NOPS = 0;         // Stage 2 static NOPS (0 for Stage 3)
constexpr uint32_t CT_EPS = 1;          // f32_bits(1e-6)
constexpr uint32_t CT_INV_D = 2;        // f32_bits(1.0 / 3072.0)
constexpr uint32_t CT_VBASE_IMG = 3;    // Stage 3 base tile offset in C_VEC for layer 0..29 (IV_STRIDE each)
constexpr uint32_t CT_BPATCH_OFF = 4;   // Stage 3 v_patch_b tile offset in C_VEC
constexpr uint32_t CT_BPOUT_OFF = 5;    // Stage 3 v_proj_out_b tile offset in C_VEC
constexpr uint32_t CT_WPATCH_OFF = 6;   // Stage 3 v_patch_w byte offset in w_misc (arena 30)
constexpr uint32_t CT_WPOUT_OFF = 7;    // Stage 3 v_proj_out_w byte offset in w_misc (arena 30)
constexpr uint32_t CT_ACC = 8;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X = 0;
constexpr uint32_t R_Y = 1;
constexpr uint32_t R_LIN = 2;
constexpr uint32_t R_WFX = 3;
constexpr uint32_t R_WFY = 4;
constexpr uint32_t R_IF0X = 5;
constexpr uint32_t R_IF0Y = 6;
constexpr uint32_t R_IF1X = 7;
constexpr uint32_t R_IF1Y = 8;
constexpr uint32_t R_HUBX = 9;
constexpr uint32_t R_HUBY = 10;
constexpr uint32_t R_COLX = 11;
constexpr uint32_t R_ROWY = 12;
constexpr uint32_t R_ROWX0 = 13;
constexpr uint32_t R_ROWX1 = 14;
constexpr uint32_t R_GX0 = 15;
constexpr uint32_t R_GY0 = 16;
constexpr uint32_t R_GX1 = 17;
constexpr uint32_t R_GY1 = 18;
constexpr uint32_t R_NOCY0 = 19;    // 19..28: physical NoC Y for logical rows 0..9
constexpr uint32_t R_N = 29;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_BUF0 = 0;          // 0..21: B_CTOK .. B_VAC_ALL (22 buffers)
constexpr uint32_t C_VEC = 22;          // static biases, norm weights, clean t=0 mods
constexpr uint32_t C_STEPMOD = 23;      // Stage 3 runtime step modulations
constexpr uint32_t C_ROPE_CLEAN = 24;   // [26 cos, 26 sin] bf16
constexpr uint32_t C_ROPE_FUT = 25;     // [14 cos, 14 sin] bf16
constexpr uint32_t C_MSK_CROSS = 26;    // [5] bf16
constexpr uint32_t C_MSK_CLEAN = 27;    // [169] bf16
constexpr uint32_t C_MSK_FUT = 28;      // [140] bf16
constexpr uint32_t C_CONST = 29;        // [4] bf16
constexpr uint32_t C_OPTAB = 30;        // Stage 2 VidOp[NOPS] (128B/page)
constexpr uint32_t C_CTRL = 31;         // Stage 3 CTRL_BUF (128B ROW_MAJOR: [imagine_steps, delta0..7])
constexpr uint32_t C_COREXY = 32;       // 256B core_xy lookup
constexpr uint32_t C_WA0 = 33;          // 33..65: 33 arenas (0..29=video layers, 30=misc, 31=vckv, 32=ackv)
constexpr uint32_t N_COMMON = 66;

}  // namespace lvv
