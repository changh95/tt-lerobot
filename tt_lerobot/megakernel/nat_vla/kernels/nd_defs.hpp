// SPDX-License-Identifier: Apache-2.0
//
// Stage 3 (NAT_DECODE) persistent 1-column-per-DRAM-bank multi-step autoregressive 16L LFM2-350M
// + 25,600-vocab bf16 HiFi4 lm_head + exact on-device greedy argmax!
//
// Topology (100% portable across ALL Blackhole chips via dynamic discover_bank_columns!):
//   - 8 dedicated bank columns: West (0..3) + East (east_x..east_x+3), rows y = 0..7 -> 64 compute cores
//   - 32 Owners (y = 0..3): own hidden tile m = ci*4 + y, resident gamma[33], conv_w[10], conv_state[10][2]
//   - ShortConv (10 layers): 100% local in-L1 conv1d update on Owners (y = 0..3) -> ZERO DRAM conv_state writes!
//   - FullAttn (6 layers): Column ci owns KV head kh = ci + Q heads (2*ci, 2*ci+1);
//       y=0 -> Q0+FlashAttn, y=1 -> Q1+FlashAttn, y=2 -> K+in-L1 dec_k[6], y=3 -> V+in-L1 dec_v[6]!
//   - Hubs in column NCOL-1: H0 = (NCOL-1, 9) [RMS + x_g mcast + argmax], H1 = (NCOL-1, 8) [op-out mcast]
#pragma once
#include <cstdint>

namespace nd {

#ifndef NAT_NCOL
#define NAT_NCOL 11
#endif
#ifndef DEC_W_BF16
#define DEC_W_BF16 0
#endif

constexpr uint32_t NCOL = NAT_NCOL;
static_assert(NCOL == 11 || NCOL == 12, "NAT_DECODE runs on 11x10 or 12x10");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;

constexpr uint32_t H0_X = NCOL - 1;
constexpr uint32_t H0_Y = 9;
constexpr uint32_t H1_X = NCOL - 1;
constexpr uint32_t H1_Y = 8;

// ------------------------------------------------------------------ LFM2-350M constants (tiles)
constexpr uint32_t D_T = 32;            // hidden 1024
constexpr uint32_t I_T = 144;           // MLP 4608
constexpr uint32_t N_LAYERS = 16;
constexpr uint32_t N_CONV = 10;
constexpr uint32_t N_FULL = 6;
constexpr uint32_t H_Q = 16;
constexpr uint32_t H_KV = 8;
constexpr uint32_t DH_T = 2;            // head_dim 64
constexpr uint32_t MAX_PT = 12;         // supports P up to 384 (PT in {6, 8, 12})
constexpr uint32_t MAX_DEC_STEPS = 32;  // 1 decode KV tile per head
constexpr uint32_t NAT_VOCAB = 25600;
constexpr uint32_t LM_TILES = 800;      // 8 banks * 100 tiles/bank!
constexpr uint32_t OUT_TOK_WORDS = 64;  // [n_gen, t_start, t_tok0, t_end, tok_0..tok_31, pad...]
constexpr uint32_t N_BANKS = 8;

constexpr uint32_t T16 = 2048;
constexpr uint32_t T8 = 1088;
constexpr uint32_t T32 = 4096;

// Weight streaming page geometry (exact 16-17 KB NoC bursts in BOTH bfp8 & bf16 modes!)
constexpr uint32_t W_IS_BF16 = DEC_W_BF16;
constexpr uint32_t W_TB = W_IS_BF16 ? T16 : T8;
constexpr uint32_t DPAGE_T = W_IS_BF16 ? 8u : 16u;     // tiles per backbone weight page
constexpr uint32_t DPAGE_B = DPAGE_T * W_TB;           // 17,408 B (bfp8) or 16,384 B (bf16)
constexpr uint32_t W_RING_PAGES = 16;                  // 278 KB (bfp8) or 262 KB (bf16)
constexpr uint32_t LM_PAGE_T = 8;                      // bf16 lm_head page = 16,384 B exact!
constexpr uint32_t LM_PAGE_B = LM_PAGE_T * T16;
constexpr uint32_t WLM_RING_PAGES = 8;                 // 128 KB (depth-8 trid!)

constexpr uint32_t FULL_MASK = (1u << 2) | (1u << 5) | (1u << 8) | (1u << 10) | (1u << 12) | (1u << 14);
FORCE_INLINE bool is_full_layer(uint32_t l) { return (FULL_MASK & (1u << l)) != 0u; }

// Per-row MLP split: y = 4,5 own 3 pairs (K_down = 24); y = 0..3,6,7 own 2 pairs (K_down = 16)
FORCE_INLINE uint32_t mlp_pairs_for_y(uint32_t y) { return (y == 4u || y == 5u) ? 3u : 2u; }
FORCE_INLINE uint32_t row_h_tiles_for_y(uint32_t y) { return 8u * mlp_pairs_for_y(y); }  // 24 or 16
FORCE_INLINE uint32_t lm_tiles_for_y(uint32_t y) { return (y >= 4u) ? 13u : 12u; }

// ------------------------------------------------------------------ circular buffers (0..29, strict 1P/1C!)
// Group 1: STRICTLY BRISC/NCRISC -> TRISC0
constexpr uint32_t CB_IN0 = 0;       // bf16 32: x_g / ctx / out_hidden broadcast (BRISC->TRISC)
constexpr uint32_t CB_HG = 1;        // bf16 24: row h slice for w_down (BRISC->TRISC)
constexpr uint32_t CB_W = 2;         // bfp8/bf16 W_RING_PAGES*DPAGE_T: 16L weight ring (NCRISC->TRISC)
constexpr uint32_t CB_WLM = 3;       // bf16 WLM_RING_PAGES*LM_PAGE_T: lm_head HiFi4 ring (NCRISC->TRISC)
constexpr uint32_t CB_ROPE = 4;      // bf16 4: [cos0, cos1, sin0, sin1] (BRISC->TRISC)
constexpr uint32_t CB_GAMMA = 5;     // bf16 33: resident owner norm weights (BRISC->TRISC)
constexpr uint32_t CB_CW = 6;        // bf16 10: resident owner conv_w (BRISC->TRISC)
constexpr uint32_t CB_CS_IN = 7;     // bf16 2: per-layer [s0, s1] conv_state input (BRISC->TRISC)
constexpr uint32_t CB_QKN = 8;       // bf16 12: resident Q/K norm weights (BRISC->TRISC)
constexpr uint32_t CB_PRE_KV = 9;    // bf16 2*MAX_PT*DH_T (48): prefix K + V on y=0,1 (BRISC->TRISC)
constexpr uint32_t CB_DEC_KV = 10;   // bf16 2*DH_T (4): decode K + V on y=0,1 (BRISC->TRISC)
constexpr uint32_t CB_MSK = 11;      // bf16 MAX_PT+1 (13): prefix vmask + dec cmask (BRISC->TRISC)
constexpr uint32_t CB_EMB = 12;      // bf16 1: owner token embed tile (BRISC->TRISC)
constexpr uint32_t CB_ROUT = 13;     // bf16 1: scalar r landing on compute cores (BRISC->TRISC)
constexpr uint32_t CB_RED = 14;      // fp32 8 (UnpackToDestFp32): owner reduce landing (BRISC->TRISC)
constexpr uint32_t CB_H0_SQ = 15;    // fp32 32: H0 gathered x_sq partial tiles (BRISC->TRISC)
// Group 2: STRICTLY TRISC2 -> BRISC
constexpr uint32_t CB_O16 = 16;      // bf16 4: general bf16 output staging
constexpr uint32_t CB_O32 = 17;      // fp32 4: x_sq / out_proj / w_down partials / lm_head logits
constexpr uint32_t CB_CS_OUT = 18;   // bf16 1: new bx for BRISC conv_state update
constexpr uint32_t CB_H0_R = 19;     // bf16 1: H0 computed scalar r output
// Group 3: STRICTLY TRISC2 -> TRISC0
constexpr uint32_t CB_XRES = 20;     // fp32 2 (UnpackToDestFp32): owner residual ping-pong
constexpr uint32_t CB_Q = 21;        // bf16 2: y=0,1 local Q after Q-RMSNorm+RoPE
constexpr uint32_t CB_IR = 22;       // fp32 2: QK-RMSNorm partial / rstd
constexpr uint32_t CB_SS = 23;       // bf16 8: FlashAttn scores / P
constexpr uint32_t CB_M = 24;        // bf16 2: FlashAttn rowmax
constexpr uint32_t CB_PL = 25;       // fp32 2 (UnpackToDestFp32): FlashAttn l
constexpr uint32_t CB_OP = 26;       // fp32 2 (UnpackToDestFp32): FlashAttn online O
// Group 4: Static / BRISC-private
constexpr uint32_t CB_CONST = 27;    // bf16 3: ONES, IDENT, ZERO (BRISC->TRISC)
constexpr uint32_t CB_SYNC = 28;     // raw 8192 B: sync + argmax + out_tokens + rope/emb scratch
constexpr uint32_t CB_STATE = 29;    // raw 20*T16 (40,960 B): BRISC-private conv_state[10][2] / dec_kv[6][2]
constexpr uint32_t N_CBS = 30;

constexpr uint32_t CONST_ONES = 0;
constexpr uint32_t CONST_IDENT = 1;
constexpr uint32_t CONST_ZERO = 2;
constexpr uint32_t N_CONSTS = 3;

// ------------------------------------------------------------------ sync words (16 B apart in CB_SYNC[0..1023])
constexpr uint32_t DSTRIDE = 16;
constexpr uint32_t DS_XG_ARR = 1;     // H0: 32 owner (x_g + x_sq) deposits
constexpr uint32_t DS_XG_RDY = 2;     // H0: 32 owner CB_IN0 ready credits (operator RMSNorm)
constexpr uint32_t DS_XG_FLAG = 3;    // owners: op x_g landed in CB_IN0
constexpr uint32_t DS_R_FLAG = 4;     // owners: op scalar r landed in CB_ROUT
constexpr uint32_t DS_XM_RDY = 21;    // H0: 64 main CB_IN0 ready credits (FFN RMSNorm)
constexpr uint32_t DS_XM_FLAG = 22;   // mains: FFN x_mid_g landed in CB_IN0
constexpr uint32_t DS_RM_FLAG = 23;   // mains: FFN scalar r_2 landed in CB_ROUT
constexpr uint32_t DS_OP_ARR = 5;     // H1: 32 operator output tiles landed
constexpr uint32_t DS_OP_RDY = 6;     // H1: 64 main CB_IN0 ready credits for out_proj
constexpr uint32_t DS_OP_FLAG = 7;    // mains: op output landed in CB_IN0
constexpr uint32_t DS_O_ARR = 8;      // owner (y=0..3): 1 out_proj partial from (ci, y+4)
constexpr uint32_t DS_DK_RDY = 9;     // y=2: 2 credits from y=0,1 CB_DEC_KV ready
constexpr uint32_t DS_DV_RDY = 10;    // y=3: 2 credits from y=0,1 CB_DEC_KV ready
constexpr uint32_t DS_DK_FLAG = 11;   // y=0,1: dec_k landed in CB_DEC_KV[0..1]
constexpr uint32_t DS_DV_FLAG = 12;   // y=0,1: dec_v landed in CB_DEC_KV[2..3]
constexpr uint32_t DS_H_ARR = 13;     // row leader (0, y): 8 MLP h deposits
constexpr uint32_t DS_H_RDY = 14;     // row leader (0, y): 7 peer CB_HG ready credits
constexpr uint32_t DS_H_FLAG = 15;    // row peers: h slice landed in CB_HG
constexpr uint32_t DS_RED_ARR = 16;   // owner (y=0..3): 8 Down partial deposits
constexpr uint32_t DS_LM_RDY = 17;    // H0: 64 main CB_IN0 ready credits for lm_head
constexpr uint32_t DS_LM_FLAG = 18;   // mains: hidden landed in CB_IN0 for lm_head
constexpr uint32_t DS_LM_ARR = 19;    // H0: 64 main argmax deposits
constexpr uint32_t DS_TOK_FLG = 20;   // all cores: [tok_id, done] landed in DS_TOK_MSG!
constexpr uint32_t DS_SRC0 = 24;      // 24..31: sender-local mcast flag sources (8 slots)
constexpr uint32_t DS_CTRL = 40;      // 40..43 (64 B, 64B-aligned: 40*16 = 640!)
constexpr uint32_t DS_TOK_MSG = 44;   // 44 (16 B): [nat_tok_id, done, step_next, 0]
constexpr uint32_t DS_WORDS = 64;

// Byte offsets inside CB_SYNC (total 8,192 B, all 64B-aligned!)
constexpr uint32_t CB_SYNC_BYTES = 8192;
constexpr uint32_t DS_ARGMAX_OFF = 1024;   // 64 * 16 B = 1024 B: [max_ord_i32, max_idx_u32, 0, 0]
constexpr uint32_t DS_OUT_TOK_OFF = 2048;  // 64 * 4 B = 256 B: out_tokens staging on H0
constexpr uint32_t DS_ROPE_OFF = 2560;     // 256 B (64B-aligned): per-step RoPE [cos(64)|sin(64)] bf16
constexpr uint32_t DS_EMB_OFF = 3072;      // 64 B (64B-aligned): per-step owner embed 32 bf16

// ------------------------------------------------------------------ role bits
constexpr uint32_t DR_MAIN = 1;       // 64 compute cores (ci=0..7, y=0..7)
constexpr uint32_t DR_OWNER = 2;      // 32 owners (ci=0..7, y=0..3)
constexpr uint32_t DR_Q0 = 4;         // y=0: Q head 2*ci + FlashAttn
constexpr uint32_t DR_Q1 = 8;         // y=1: Q head 2*ci + 1 + FlashAttn
constexpr uint32_t DR_KV_K = 16;      // y=2: KV head ci K + dec_k
constexpr uint32_t DR_KV_V = 32;      // y=3: KV head ci V + dec_v
constexpr uint32_t DR_ROWLEAD = 64;   // ci=0, y=0..7: MLP row AllGather leader
constexpr uint32_t DR_H0 = 128;       // (H0_X, H0_Y): RMS + x_g mcast + argmax hub
constexpr uint32_t DR_H1 = 256;       // (H1_X, H1_Y): op-out (y_conv / ctx) mcast hub

// ------------------------------------------------------------------ per-core runtime args
constexpr uint32_t DA_CI = 0;         // compute column index (0..7)
constexpr uint32_t DA_Y = 1;          // row index (0..9)
constexpr uint32_t DA_ROLE = 2;
constexpr uint32_t DA_OWNER_M = 3;    // owner tile m (0..31) for y=0..3; target owner m for y=4..7
constexpr uint32_t DA_LM_TILE0 = 4;   // first lm_head output tile (0..799)
constexpr uint32_t DA_LM_TILES = 5;   // lm_head output tiles (12 for y=0..3, 13 for y=4..7)
constexpr uint32_t DA_BANK = 6;       // dedicated DRAM bank (0..7)
constexpr uint32_t DA_OFF_CONV = 7;   // byte offset in conv layer arena
constexpr uint32_t DA_PG_CONV = 8;    // pages per conv layer
constexpr uint32_t DA_OFF_ATTN = 9;   // byte offset in attn layer arena
constexpr uint32_t DA_PG_ATTN = 10;   // pages per attn layer
constexpr uint32_t DA_OFF_LM = 11;    // byte offset in bf16 w_lm arena
constexpr uint32_t DA_PG_LM = 12;     // bf16 pages for lm_head (48 or 52)
constexpr uint32_t DA_ROW0X = 13;     // NoC x of (cols[0], y)
constexpr uint32_t DA_ROW0Y = 14;     // NoC y of (cols[0], y)
constexpr uint32_t DA_NOCX = 15;      // this core's NoC x
constexpr uint32_t DA_NOCY = 16;      // this core's NoC y
constexpr uint32_t DA_NOCY0 = 17;     // 17..24: NoC y of rows 0..7 in THIS column
constexpr uint32_t DA_N_RT = 25;

// ------------------------------------------------------------------ common runtime args
constexpr uint32_t DC_ALL_X0 = 0;
constexpr uint32_t DC_ALL_Y0 = 1;
constexpr uint32_t DC_ALL_X1 = 2;
constexpr uint32_t DC_ALL_Y1 = 3;
constexpr uint32_t DC_OW_X0 = 4;      // 16 west owner cores (0..3, 0..3)
constexpr uint32_t DC_OW_Y0 = 5;
constexpr uint32_t DC_OW_X1 = 6;
constexpr uint32_t DC_OW_Y1 = 7;
constexpr uint32_t DC_OE_X0 = 8;      // 16 east owner cores (east_x..east_x+3, 0..3)
constexpr uint32_t DC_OE_Y0 = 9;
constexpr uint32_t DC_OE_X1 = 10;
constexpr uint32_t DC_OE_Y1 = 11;
constexpr uint32_t DC_MW_X0 = 12;     // 32 west main cores (0..3, 0..7)
constexpr uint32_t DC_MW_Y0 = 13;
constexpr uint32_t DC_MW_X1 = 14;
constexpr uint32_t DC_MW_Y1 = 15;
constexpr uint32_t DC_ME_X0 = 16;     // 32 east main cores (east_x..east_x+3, 0..7)
constexpr uint32_t DC_ME_Y0 = 17;
constexpr uint32_t DC_ME_X1 = 18;
constexpr uint32_t DC_ME_Y1 = 19;
constexpr uint32_t DC_RW_X0 = 20;     // west row x range (0..3)
constexpr uint32_t DC_RW_X1 = 21;
constexpr uint32_t DC_RE_X0 = 22;     // east row x range (east_x..east_x+3)
constexpr uint32_t DC_RE_X1 = 23;
constexpr uint32_t DC_H0_X = 24;
constexpr uint32_t DC_H0_Y = 25;
constexpr uint32_t DC_H1_X = 26;
constexpr uint32_t DC_H1_Y = 27;
constexpr uint32_t DC_CTRL = 28;
constexpr uint32_t DC_ACT_EMB = 29;   // [25600, 1024] bf16 ROW_MAJOR action token embeddings
constexpr uint32_t DC_ROPE = 30;      // [max_pos, 128] bf16 ROW_MAJOR [cos|sin_signed]
constexpr uint32_t DC_VMASK = 31;     // [32, P] bf16 prefix key mask
constexpr uint32_t DC_CMASK = 32;     // [32*32, 32] bf16 decode causal row masks
constexpr uint32_t DC_CONST = 33;     // [32, 96] bf16 ONES/IDENT/ZERO
constexpr uint32_t DC_OUT_HIDDEN = 34;// [32, 1024] bf16 from NAT_PREFIX!
constexpr uint32_t DC_CONV_STATE = 35;// [10*64*32, 32] bf16 from NAT_PREFIX!
constexpr uint32_t DC_NORMW = 36;     // [33*32*32, 32] bf16 unfolded norm gamma tiles
constexpr uint32_t DC_CONVW = 37;     // [10*32*32, 32] bf16 compact conv_w tiles
constexpr uint32_t DC_QKNORM = 38;    // [6*4*32, 32] bf16 Q/K norm tiles
constexpr uint32_t DC_WLM = 39;       // 8-bank bf16 lm_head arena
constexpr uint32_t DC_OUT_TOKENS = 40;// [1, 64] uint32 ROW_MAJOR out_tokens
constexpr uint32_t DC_W = 41;         // 41..56 (16 per-layer unified arenas)
constexpr uint32_t DC_PRE_K = 57;     // 57..62 (6 prefix K caches from NAT_PREFIX)
constexpr uint32_t DC_PRE_V = 63;     // 63..68 (6 prefix V caches from NAT_PREFIX)
constexpr uint32_t DC_N_COMMON = 69;

// ------------------------------------------------------------------ compile-time args
constexpr uint32_t DT_EPS = 0;        // fp32 bits of 1e-5
constexpr uint32_t DT_ACC = 1;        // TensorAccessorArgs(DRAM)

}  // namespace nd
