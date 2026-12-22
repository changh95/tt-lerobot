// SPDX-License-Identifier: Apache-2.0
//
// Stage 2 (FASTWAM_VIDEO_PREFILL) persistent megakernel on 11x10 = 110 Blackhole cores:
//   - Proprio encoder (8->4096) + context assembly [129, 4096]
//   - Video & Action text_embedding (4096->3072->3072 & 4096->1024->1024, GELU-tanh)
//   - 30 Action layers' precomputed Cross-Attn K/V + WanRMSNorm(3072) -> K_ac_all, V_ac_all
//   - 29 full Wan2.2-TI2V-5B Video DiT layers + Layer 29 K/V -> K_v_all, V_v_all
#pragma once
#include <cstdint>
#include "../../fw_common.hpp"

#ifndef FW_NCOL
#define FW_NCOL 11
#endif

namespace fp {

constexpr uint32_t NCOL = FW_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "FASTWAM_VIDEO_PREFILL runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 8;        // 11 weight feeders: (0..NCOL-1, 8)
constexpr uint32_t IF_Y = 9;        // up to 5 input feeders: (0..M-1, 9)
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

constexpr uint32_t PIECE = 16;      // K-piece for every matmul (32=2*16, 96=6*16, 128=8*16, 448=28*16)
constexpr uint32_t W_SLOTS = 4;     // 4 double-buffered weight slots (4 * 32 tiles)
constexpr uint32_t IN0_SLOTS = 3;   // 3 streaming input slots for Case B (FFN.2 K_t=448)

// ------------------------------------------------------------------ Op kinds
constexpr uint32_t OP_DONE = 0;
constexpr uint32_t OP_COPY_CTX = 1;  // copy text_ctx[0..3] -> ctx[0..3] & proprio(state) -> ctx[4]
constexpr uint32_t OP_MM = 2;        // Case A (K_t <= 128, L1-resident IN0) or Case B (K_t == 448, q-outer)
constexpr uint32_t OP_NORM = 3;      // LayerNorm(3072) + mod/affine OR WanRMSNorm(3072) + optional 3D RoPE
constexpr uint32_t OP_ATTN = 4;      // 24-head SDPA on 96 cores (4 rows x 24 heads, KV_MT in {4, 5})
constexpr uint32_t OP_INIT_X = 5;    // convert bf16 video_tokens [4, 96] -> fp32 x_v [4, 96]

// OP_MM flags (bitmask)
constexpr uint32_t MF_LARGEK = 1;    // Case B: q-outer, p-inner with L1 fp32 partials (K_t == 448, np <= 5)
constexpr uint32_t MF_WBF16 = 2;     // weights are bf16 (2048 B/tile) instead of bfp8 (1088 B/tile)
constexpr uint32_t MF_GELU = 4;      // apply GELU-tanh after bias
constexpr uint32_t MF_RES_ADD = 8;   // fp32 residual add: dst = x_v + out (writes fp32!)
constexpr uint32_t MF_RES_GATE = 16; // fp32 gated residual: dst = x_v + gate * out (writes fp32!)
constexpr uint32_t MF_HAS_BIAS = 32; // add bias from VEC[bias_off + col]
constexpr uint32_t MF_ROW0_ONLY = 64;// only write row tile 0 into dst_row_off (for proprio -> ctx[4])

// OP_NORM flags (bitmask)
constexpr uint32_t NF_RMS = 1;       // 0 = LayerNorm (subtract mean, variance), 1 = WanRMSNorm (sum x^2)
constexpr uint32_t NF_ROPE = 2;      // apply Half-Split 3D RoPE (only when NF_RMS && M == 4)
constexpr uint32_t NF_IN_FP32 = 4;   // input buffer is fp32 (x_v) instead of bf16 (q_v / k_tmp / vc_k / k_ac)
constexpr uint32_t NF_AFFINE = 8;    // multiply by VEC[w_off] and add VEC[b_off] (used for both mod & norm3!)

// Buffer IDs (indices into common runtime args C_BUF0 .. C_BUF19)
constexpr uint32_t B_VTOK = 0;       // [128, 3072] bf16 input from Stage 1
constexpr uint32_t B_TEXT = 1;       // [128, 4096] bf16 UMT5 host embeddings
constexpr uint32_t B_STATE = 2;      // [32, 32]    bf16 normalized proprio state
constexpr uint32_t B_CTX = 3;        // [160, 4096] bf16 [text(0..127), proprio(128), 0(129..159)]
constexpr uint32_t B_VCTX = 4;       // [160, 3072] bf16 video text_embedding output
constexpr uint32_t B_ACTX = 5;       // [160, 1024] bf16 action text_embedding output
constexpr uint32_t B_XV = 6;         // [128, 3072] fp32 video residual stream
constexpr uint32_t B_XNV = 7;        // [128, 3072] bf16 normalized video tokens
constexpr uint32_t B_QV = 8;         // [128, 3072] bf16 Q scratch
constexpr uint32_t B_KTMP = 9;       // [128, 3072] bf16 K scratch (pre-norm/rope)
constexpr uint32_t B_CTXV = 10;      // [128, 3072] bf16 attention output scratch
constexpr uint32_t B_HV = 11;        // [128, 14336] bf16 FFN hidden scratch
constexpr uint32_t B_VCK = 12;       // [160, 3072] bf16 video cross-attn K scratch
constexpr uint32_t B_VCV = 13;       // [160, 3072] bf16 video cross-attn V scratch
constexpr uint32_t B_KV_ALL = 14;    // [30*128, 3072] bf16 output Video self-attn K cache
constexpr uint32_t B_VV_ALL = 15;    // [30*128, 3072] bf16 output Video self-attn V cache
constexpr uint32_t B_KAC_ALL = 16;   // [30*160, 3072] bf16 output Action cross-attn K cache
constexpr uint32_t B_VAC_ALL = 17;   // [30*160, 3072] bf16 output Action cross-attn V cache
constexpr uint32_t B_TBUF = 18;      // [160, 3072] bf16 temp scratch (for text_emb hidden layer!)

// Op descriptor record (stored in DRAM op-table, 24 uint32 words = 96 bytes per op)
struct VidOp {
    uint32_t kind;
    uint32_t flags;
    uint32_t m_t;        // row tiles: 1, 4, or 5
    uint32_t k_t;        // K tiles: 1, 32, 96, 128, 448 (or KV_MT for OP_ATTN)
    uint32_t n_t;        // N tiles: 32, 96, 128, 192, 288, 448
    uint32_t src_buf;    // B_* input (for OP_ATTN: Q buf)
    uint32_t dst0_buf;   // B_* output 0 (for OP_ATTN: K buf; for OP_NORM: dst buf)
    uint32_t dst1_buf;   // B_* output 1 (for fused KV/QKV; for OP_ATTN: V buf)
    uint32_t dst2_buf;   // B_* output 2 (for fused QKV; for OP_ATTN: out buf)
    uint32_t dst0_r0;    // row-tile offset inside dst0_buf (e.g. layer * 4 or layer * 5)
    uint32_t dst1_r0;    // row-tile offset inside dst1_buf
    uint32_t dst2_r0;    // row-tile offset inside dst2_buf
    uint32_t split_nt;   // if > 0: split output cols into dst0/dst1/dst2 every split_nt cols (96)
    uint32_t w_arena_id; // index into C_WA0..C_WA31 (0..29 = video layer, 30 = misc, 31 = action_ckv)
    uint32_t w_off;      // byte offset inside that 8-bank weight arena
    uint32_t vec0_off;   // tile offset in VEC (bias for OP_MM; norm weight / 1+scale for OP_NORM)
    uint32_t vec1_off;   // tile offset in VEC (gate for MF_RES_GATE; shift/bias for OP_NORM)
    uint32_t src_r0;     // row-tile offset inside src_buf (for OP_NORM on K_ac_all[l]!)
    uint32_t aux0;       // for OP_ATTN: mask tile index (0 = self 98, 1 = cross 129); for OP_NORM: n_groups (24 or 16)
    uint32_t aux1;       // for OP_NORM: tiles_per_group (4 or 6)
    uint32_t aux2;       // reserved
    uint32_t aux3;       // reserved
    uint32_t aux4;       // reserved
    uint32_t aux5;       // reserved
};
static_assert(sizeof(VidOp) == 96, "VidOp must be 96 bytes");
constexpr uint32_t MAX_OPS = 512;

// ------------------------------------------------------------------ Circular Buffers (0..24)
// Dynamic CBs re-pointed into CB_ARENA (640 KB contiguous L1 arena!) per op:
constexpr uint32_t CB_IN0 = 0;     // bf16 matmul input
constexpr uint32_t CB_W8 = 1;      // bfp8 weights
constexpr uint32_t CB_W16 = 2;     // bf16 weights
constexpr uint32_t CB_S16 = 3;     // bf16 side (bias / gate / norm w & b / cos & sin)
constexpr uint32_t CB_S32 = 4;     // fp32 side (UnpackToDestFp32: residual x_v in MF_RES_*)
constexpr uint32_t CB_PART = 5;    // fp32 partials (UnpackToDestFp32: Case B FFN.2 up to 10 tiles!)
constexpr uint32_t CB_O16 = 6;     // bf16 output
constexpr uint32_t CB_O32 = 7;     // fp32 output
constexpr uint32_t CB_X32 = 8;     // fp32 norm input (UnpackToDestFp32)
constexpr uint32_t CB_X16 = 9;     // bf16 norm input (for NF_IN_FP32 == 0)
constexpr uint32_t CB_STAT = 10;   // fp32 norm local stats / leader gather buffer (FPU operand)
constexpr uint32_t CB_TOT = 11;    // fp32 norm leader total / reduced tile (FPU operand)
constexpr uint32_t CB_MR = 12;     // fp32 norm [mu, rstd] or [rstd] broadcast (UnpackToDestFp32)
constexpr uint32_t CB_Q = 13;      // bf16 attn Q (4 tiles)
constexpr uint32_t CB_K = 14;      // bf16 attn K (<= 20 tiles)
constexpr uint32_t CB_V = 15;      // bf16 attn V (<= 20 tiles)
constexpr uint32_t CB_SC = 16;     // bf16 attn scores / P (<= 5 tiles)
constexpr uint32_t CB_M = 17;      // bf16 attn row max (1 tile)
constexpr uint32_t CB_MF = 18;     // fp32 attn row max / inv_l (UnpackToDestFp32)
constexpr uint32_t CB_PF = 19;     // fp32 attn P_unnorm (FPU operand, <= 5 tiles)
constexpr uint32_t CB_MSK = 20;    // bf16 attn mask (1 tile)
// Static CBs (never re-pointed):
constexpr uint32_t CB_CONST = 21;  // bf16 [4] resident constants
constexpr uint32_t CB_OPD = 22;    // raw [128 B] x 4 slots NCRISC -> TRISC
constexpr uint32_t CB_SYNC = 23;   // raw [2048 B] sync words + core_xy table (256 B) + cur VidOp (96 B)
constexpr uint32_t CB_ARENA = 24;  // raw [640 KB] contiguous L1 working arena!
constexpr uint32_t N_CBS = 25;

constexpr uint32_t ARENA_BYTES = 696320;  // 680 KB = 640*1088 = 340*2048 = 170*4096!
constexpr uint32_t OPD_BYTES = 128;
constexpr uint32_t STRIDE = 16;

// Sync word indices inside CB_SYNC (words 0..63 -> 1024 B):
constexpr uint32_t S_GO = 0;        // hub -> all: barrier release
constexpr uint32_t S_ARR = 1;       // all -> hub: barrier arrival
constexpr uint32_t S_NCDONE = 2;    // NCRISC -> BRISC: current op finished
constexpr uint32_t S_BRDONE = 3;    // BRISC -> NCRISC: barrier done
constexpr uint32_t S_W_VAL = 4;     // weight feeder -> column: page counter
constexpr uint32_t S_I_VAL = 5;     // input feeder -> row: piece counter
constexpr uint32_t S_SRC_GO = 6;    // hub mcast source
constexpr uint32_t S_SRC_W = 7;     // weight feeder mcast source
constexpr uint32_t S_SRC_I = 8;     // input feeder mcast source
constexpr uint32_t S_NR_ARR = 9;    // norm row leader: peer stats arrival counter
constexpr uint32_t S_NR_RDY = 10;   // norm peer: [mu, rstd] arrival counter
constexpr uint32_t S_W_RDY0 = 16;   // 16..20: weight feeder credits from compute rows 0..4
constexpr uint32_t S_I_RDY0 = 24;   // 24..35: input feeder credits from compute cols 0..11
constexpr uint32_t COREXY_OFF = 64 * STRIDE;         // 1024..1280: uint8 noc_x[110], noc_y[110]
constexpr uint32_t CUROP_OFF = COREXY_OFF + 256;     // 1280..1376: current VidOp shared NCRISC->BRISC
constexpr uint32_t SYNC_BYTES = 2048;

// TRISC OPD word indices (32 uint32 = 128 B):
constexpr uint32_t OD_KIND = 0;
constexpr uint32_t OD_FLAGS = 1;
constexpr uint32_t OD_KT = 2;
constexpr uint32_t OD_NP = 3;       // pairs assigned to this column (for OP_MM) or tiles_per_group (OP_NORM)
constexpr uint32_t OD_ARG0 = 4;     // is_leader (OP_NORM) or kv_mt (OP_ATTN)
constexpr uint32_t OD_ARG1 = 5;     // n_groups (OP_NORM)
constexpr uint32_t OD_BASE = 6;     // cbase(CB_ARENA)
constexpr uint32_t OD_N = 7;

// ------------------------------------------------------------------ Arena layouts (all inside 640 KB CB_ARENA!)
// 1) OP_MM Case A (K_t <= 128):
//    - IN0  : 128 * 2048 = 262144 B (0..262144)
//    - W    : 4 * 32 * 2048 = 262144 B (bf16 max; bfp8 is 139264 B) (262144..524288)
//    - S16  : 4 * 2048 = 8192 B (bias[2] + gate[2]) (524288..532480)
//    - S32  : 2 * 4096 = 8192 B (residual[2]) (532480..540672)
//    - O16  : 2 * 2048 = 4096 B (540672..544768)
//    - O32  : 2 * 4096 = 8192 B (544768..552960)
//    - STAGE: 2 * 65536 = 131072 B (on weight/input feeders ONLY, starting at 0!)
constexpr uint32_t MMA_IN0 = 0;
constexpr uint32_t MMA_W = 262144;
constexpr uint32_t MMA_S16 = 524288;
constexpr uint32_t MMA_S32 = 532480;
constexpr uint32_t MMA_O16 = 540672;
constexpr uint32_t MMA_O32 = 544768;

// 2) OP_MM Case B (K_t == 448, np <= 5 pairs = 10 tiles, bfp8):
//    - IN0  : 3 * 16 * 2048 = 98304 B (0..98304)
//    - W    : 4 * 32 * 1088 = 139264 B (98304..237568)
//    - PART : 10 * 4096 = 40960 B (237568..278528) (ping-pong A)
//    - PARTB: 10 * 4096 = 40960 B (278528..319488) (ping-pong B? Actually we can use CB_PART[20]!)
//    - S16  : 20 * 2048 = 40960 B (10 bias + 10 gate) (319488..360448)
//    - S32  : 10 * 4096 = 40960 B (10 residual) (360448..401408)
//    - O32  : 10 * 4096 = 40960 B (401408..442368)
constexpr uint32_t MMB_IN0 = 0;
constexpr uint32_t MMB_W = 98304;
constexpr uint32_t MMB_PART = 237568;  // 20 fp32 tiles (81920 B) -> ping-pong 10+10!
constexpr uint32_t MMB_S16 = 319488;
constexpr uint32_t MMB_S32 = 360448;
constexpr uint32_t MMB_O32 = 401408;

// 3) OP_NORM (tiles_per_group <= 6, n_groups <= 24):
//    - X32  : 6 * 4096 = 24576 B (0..24576)
//    - X16  : 6 * 2048 = 12288 B (24576..36864)
//    - S16  : 16 * 2048 = 32768 B (w[6], b[6], cos[2], sin[2]) (36864..69632)
//    - STAT : 48 * 4096 = 196608 B (on leader: 24 peers * 2 tiles [sum, sq]; on peer: 2 local tiles!) (69632..266240)
//    - TOT  : 2 * 4096 = 8192 B (266240..274432)
//    - MR   : 2 * 4096 = 8192 B ([mu, rstd] or [rstd]) (274432..282624)
//    - O16  : 6 * 2048 = 12288 B (282624..294912)
//    - O32  : 2 * 4096 = 8192 B (peer sends stats via O32 -> leader STAT; leader sends MR via O32!) (294912..303104)
constexpr uint32_t NM_X32 = 0;
constexpr uint32_t NM_X16 = 24576;
constexpr uint32_t NM_S16 = 36864;
constexpr uint32_t NM_STAT = 69632;
constexpr uint32_t NM_TOT = 266240;
constexpr uint32_t NM_MR = 274432;
constexpr uint32_t NM_O16 = 282624;
constexpr uint32_t NM_O32 = 294912;

// 4) OP_ATTN (KV_MT <= 5):
//    - Q    : 4 * 2048 = 8192 B
//    - K    : 20 * 2048 = 40960 B
//    - V    : 20 * 2048 = 40960 B
//    - SC   : 5 * 2048 = 10240 B
//    - M    : 1 * 2048 = 2048 B
//    - MF   : 1 * 4096 = 4096 B
//    - PF   : 5 * 4096 = 20480 B
//    - MSK  : 1 * 2048 = 2048 B
//    - O16  : 4 * 2048 = 8192 B
constexpr uint32_t AT_Q = 0;
constexpr uint32_t AT_K = 8192;
constexpr uint32_t AT_V = 49152;
constexpr uint32_t AT_SC = 90112;
constexpr uint32_t AT_M = 100352;
constexpr uint32_t AT_MF = 102400;
constexpr uint32_t AT_PF = 106496;
constexpr uint32_t AT_MSK = 126976;
constexpr uint32_t AT_O16 = 129024;

// 5) OP_INIT_X (4 tiles per core on 96 cores -> O32[4] + X16[4]):
//    Uses NM_X16 (0..8192) and NM_O32 (16384..32768).

// Helper: split total pairs evenly across NCOL columns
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
constexpr uint32_t CT_NOPS = 0;
constexpr uint32_t CT_EPS = 1;      // f32_bits(1e-6)
constexpr uint32_t CT_INV_D = 2;    // f32_bits(1.0 / 3072.0)
constexpr uint32_t CT_ACC = 3;

// ------------------------------------------------------------------ Per-core runtime args
constexpr uint32_t R_X = 0;
constexpr uint32_t R_Y = 1;
constexpr uint32_t R_LIN = 2;
constexpr uint32_t R_WFX = 3;
constexpr uint32_t R_WFY = 4;
constexpr uint32_t R_IFX = 5;       // input feeder for row y (if y < 5)
constexpr uint32_t R_IFY = 6;
constexpr uint32_t R_HUBX = 7;
constexpr uint32_t R_HUBY = 8;
constexpr uint32_t R_COLX = 9;
constexpr uint32_t R_ROWY = 10;
constexpr uint32_t R_ROWX0 = 11;
constexpr uint32_t R_ROWX1 = 12;
constexpr uint32_t R_GX0 = 13;
constexpr uint32_t R_GY0 = 14;
constexpr uint32_t R_GX1 = 15;
constexpr uint32_t R_GY1 = 16;
constexpr uint32_t R_NOCY0 = 17;    // 17..26: physical NoC Y for logical rows 0..9
constexpr uint32_t R_N = 27;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_BUF0 = 0;      // 0..18: B_VTOK .. B_TBUF (19 buffers)
constexpr uint32_t C_VEC = 19;      // row-broadcast bf16 tiles (biases, norm weights, t=0 mods)
constexpr uint32_t C_ROPE = 20;     // 3D RoPE [cos(4*2=8t), sin(4*2=8t)] bf16 TILE_LAYOUT
constexpr uint32_t C_MSK = 21;      // 2 mask tiles: [0]=self(98), [1]=cross(129) bf16 TILE_LAYOUT
constexpr uint32_t C_CONST = 22;    // 4 constant tiles bf16 TILE_LAYOUT
constexpr uint32_t C_OPTAB = 23;    // VidOp[NOPS] table (ROW_MAJOR 96 B/page)
constexpr uint32_t C_COREXY = 24;   // 256-byte core_xy lookup table (ROW_MAJOR)
constexpr uint32_t C_WA0 = 25;      // 25..56: 32 weight arenas (0..29=video layers, 30=misc, 31=action_ckv)
constexpr uint32_t N_COMMON = 57;

}  // namespace fp
