// SPDX-License-Identifier: Apache-2.0
//
// GR00T-N1.7 Stage 3 (GR00T_DIT) megakernel constants shared by all 3 RISCs and host geometry.py.
// Runs in ONE zero-global-barrier persistent program:
//   - Boot: 64B DRAM ctrl_buf [num_steps, dt_bits] -> runtime N=1..16 with ZERO trace recapture!
//   - Boot once: StateEncoder (160 -> 1024 -> 1536) -> permanent L1 CB_SFEAT on 48 Owners!
//   - Continuous NCRISC NOC_0 depth-4 trid bfp8 weight stream (100.000% 8-bank balanced, zero pauses across N steps!)
//   - Per step k=0..N-1: ActionEncoder -> 32L AlternateVLDiT (query-row-split 64-core cross/self attn,
//     column-owned fp32 residual on 48 Owners, K-split=2 FF2 across all 96 Workers with parallel dual FF hubs H2/H3)
//     -> DiTOutputHead -> ActionDecoder -> fp32 Euler integration on H4!
#pragma once
#include <cstdint>

namespace gdx {

// ---------------------------------------------------------------- model (tiles)
constexpr uint32_t RT = 2;             // M_pad = 64 -> 2 query row tiles (row 0 = state, rows 1..40 = actions)
constexpr uint32_t D_T = 48;           // DiT width 1536
constexpr uint32_t H_T = 64;           // 32 heads x 64 padded head dim = 2048
constexpr uint32_t F_T = 192;          // DiT FF 6144
constexpr uint32_t F_HALF = 96;        // K-split=2 FF2 half = 96 f-tiles
constexpr uint32_t NHEAD = 32;         // 32 heads
constexpr uint32_t HD_T = 2;           // padded head dim 64 (scale 48^-0.5 folded into to_q!)
constexpr uint32_t N_BLOCKS = 32;      // 32 AlternateVLDiT blocks (even=cross, odd=self)
constexpr uint32_t OUT_T = 32;         // DiTOutputHead out_dim 1024 = 32 tiles
constexpr uint32_t ACT_T = 5;          // Action/State padded dim 160 = 5 tiles
constexpr uint32_t IMG_M = 4;          // 128 image cross keys = 4 tiles (single pass!)
constexpr uint32_t KV_IMG_HALF = IMG_M * HD_T;
constexpr uint32_t TXT_M = 2;          // 64 text cross keys = 2 tiles
constexpr uint32_t SELF_M = 2;         // 64 self keys = 2 tiles
constexpr uint32_t ATT_CHUNK = 7;      // 14 image keys = 2 exact chunks of 7!
constexpr uint32_t PAGE_TILES = 8;
constexpr uint32_t W8_PAGES = 72;      // 72-page (626 KB) continuous bfp8 prefetch ring (1.65 full blocks ahead!)
constexpr uint32_t MAX_NUM_STEPS = 16;
constexpr uint32_t ADA_VECS_STEP = 67; // b2_step(1) + 32*(1+scale, shift)(64) + out(1+scale, shift)(2)
constexpr uint32_t ADA_TILES = 34;     // ceil(16 * 67 / 32) = 34 compact bf16 tiles
constexpr uint32_t BIAS_TILES = 6;     // 192 compact bf16 bias vectors (0..187 step biases, 188=SE1, 189=SE2)
constexpr uint32_t BIAS_SE1 = 188;
constexpr uint32_t BIAS_SE2 = 189;
constexpr uint32_t CTRL_BYTES = 64;

// Cross-KV DRAM page strides (exact match with Stage 2B GR00T_ADAPTER!)
constexpr uint32_t KV_IMG_HEAD_T = 2 * IMG_M * HD_T;   // 56 tiles/head
constexpr uint32_t KV_IMG_BLK_T = NHEAD * KV_IMG_HEAD_T;  // 1792 tiles/block
constexpr uint32_t KV_TXT_HEAD_T = 2 * TXT_M * HD_T;   // 8 tiles/head
constexpr uint32_t KV_TXT_BLK_T = NHEAD * KV_TXT_HEAD_T;  // 256 tiles/block

// ---------------------------------------------------------------- circular buffers (identical addresses on ALL cores!)
constexpr uint32_t CB_W8 = 0;       // bfp8 [384] continuous weight ring (417,792 B)
constexpr uint32_t CB_WDEC2 = 1;    // bf16 [160] alias of CB_W8 on H4: ActionDec.W2 [32, 5] (327,680 B <= 417,792 B)
constexpr uint32_t CB_IN0 = 2;      // bf16 [96]  mcast [2, 48] activation (196,608 B)
constexpr uint32_t CB_XT32 = 3;     // fp32 [20]  alias of CB_IN0 on H4: double-buffered fp32 x_t [2, 5] (81,920 B)
constexpr uint32_t CB_WORK = 4;     // bfp8 [256] shared multi-phase arena (278,528 B)
constexpr uint32_t CB_CTX = 5;      // bf16 [136] alias of CB_WORK: ctx [2, 64] (128 tiles) & StateEnc boot [64 tiles]
constexpr uint32_t CB_FFH = 6;      // bfp8 [256] alias of CB_WORK: FF2 half [2, 96] = 192 bfp8 tiles
constexpr uint32_t CB_AKV = 7;      // bf16 [136] alias of CB_WORK: KK[0..27], VV[28..55]
constexpr uint32_t CB_S16 = 8;      // bf16 [136] alias of CB_WORK: scores bf16 [56..69]
constexpr uint32_t CB_AP = 9;       // bf16 [136] alias of CB_WORK (FPU): probs P bf16 [56..69]
constexpr uint32_t CB_A32 = 10;     // fp32 [68]  alias of CB_WORK (u32): scores fp32 [35..48] (= bf16 [70..97])
constexpr uint32_t CB_STAT = 11;    // fp32 [48]  alias of CB_WORK on H0: 48 Owner partial stats (196,608 B <= 278,528 B)
constexpr uint32_t CB_X = 12;       // fp32 [4]   double-buffered Owner residual x[0..1] (u32)
constexpr uint32_t CB_SFEAT = 13;   // fp32 [1]   permanent StateEncoder feature on Owners (u32)
constexpr uint32_t CB_PART = 14;    // fp32 [2]   FF2 K1 partial from paired K1 core (u32)
constexpr uint32_t CB_AQ = 15;      // bf16 [2]   attention Q [d=0..1] for 1 (head, row)
constexpr uint32_t CB_XT = 16;      // bf16 [10]  x_t [2, 5] broadcast from H4
constexpr uint32_t CB_RES = 17;     // bf16 [8]   boot-resident ActionEnc W1[0..4], pos_emb[5..6] / H4 b_dec2[0..4]
constexpr uint32_t CB_BIAS = 18;    // bf16 [6]   compact BroadcastType::ROW biases
constexpr uint32_t CB_ADA = 19;     // bf16 [34]  compact BroadcastType::ROW AdaLN + b2_step
constexpr uint32_t CB_MU = 20;      // fp32 [4]   mu[0..1], rstd[2..3] from H0 (u32)
constexpr uint32_t CB_STO = 21;     // fp32 [1]   packed 4-col partial stats tile (Owner -> H0)
constexpr uint32_t CB_O32F = 22;    // fp32 [4]   FPU scratch for stats (S0,Q0,S1,Q1 / H0 CB_TOT[0])
constexpr uint32_t CB_OUT = 23;     // bf16 [8]   TRISC -> BRISC outputs (also H4 fp32 mask scratch? No, separate!)
constexpr uint32_t CB_OUT32 = 24;   // fp32 [10]  fp32 TRISC -> BRISC outputs (K1 part1 [2] / H4 C_OUT & mask [10])
constexpr uint32_t CB_FO = 25;      // bfp8 [8]   double-buffered FF1 output (2 x 4 tiles)
constexpr uint32_t CB_MSK = 26;     // bf16 [4]   cross_txt_mask[0..1], self_mask[2..3]
constexpr uint32_t CB_CONST = 27;   // bf16 [14]  constant tiles
constexpr uint32_t CB_M = 28;       // bf16 [1]   att row max
constexpr uint32_t CB_MF = 29;      // fp32 [1]   att row max broadcast (u32)
constexpr uint32_t CB_CTRL = 30;    // raw [64 B] 64B ctrl_buf
constexpr uint32_t CB_SYNC = 31;    // raw [2048 B] sync words

constexpr uint32_t IN0_CAP = 128;   // 128 bfp8 = 139,264 B = 34 fp32 (lcm of 1088, 4096!)
constexpr uint32_t IN0_XFER = 96;   // 2 * 48 bfp8 = 104,448 B (1.88x less NOC_1 traffic vs bf16!)
constexpr uint32_t XT32_SLOT = 17;  // 34 % 17 == 0 -> exact double-buffered fp32 x_t on H4!
constexpr uint32_t WORK_CAP = 256;  // 256 bfp8 = 278,528 B
constexpr uint32_t CTX_CAP = 136;   // 136 bf16 = 278,528 B (ctx uses [0..127])
constexpr uint32_t A32_CAP = 68;    // 68 fp32 = 278,528 B
constexpr uint32_t AKV_KK = 0;      // bf16 [0..27]
constexpr uint32_t AKV_VV = 8;      // bfp8 [8..15] (contiguous after AKV_KK [0..7]!)
constexpr uint32_t S16_OFF = 56;    // bf16 [56..69]
constexpr uint32_t AP_P = 72;       // bf16 [72..85] (100% disjoint from S16 [56..69] inside CTX_CAP=136!)
constexpr uint32_t A32_S = 35;      // fp32 [35..48] (= bf16 [70..97], zero overlap!)
constexpr uint32_t FFH_CAP = 192;   // 2 * 96 bfp8 (fits inside CB_FFH 256!)
constexpr uint32_t OUT_CAP = 8;
constexpr uint32_t FO_CAP = 4;      // 2 f-tiles x 2 rows = 4 bfp8 tiles

// constants (CB_CONST tile index)
constexpr uint32_t C_ONES = 0;      // all 1.0
constexpr uint32_t C_IDENT = 1;     // 32x32 identity
constexpr uint32_t C_ZERO = 2;      // all 0.0
constexpr uint32_t C_L0 = 3;        // 3..6: ones in col q (q = 0..3 = S0, Q0, S1, Q1)
constexpr uint32_t C_B0 = 7;        // 7..10: 1/1536 in row q (q = 0..3)
constexpr uint32_t C_ACT_R0 = 11;   // row 0 = 0.0, rows 1..31 = 1.0
constexpr uint32_t C_ACT_R1 = 12;   // rows 0..8 = 1.0, rows 9..31 = 0.0 (actions 32..40)
constexpr uint32_t C_ROW0 = 13;     // row 0 = 1.0, rows 1..31 = 0.0 (state token!)
constexpr uint32_t N_CONST = 14;

// ---------------------------------------------------------------- sync words (16B stride)
constexpr uint32_t SYNC_STRIDE = 16;
constexpr uint32_t S_SE_ARR = 0;     // H4: StateEnc W1 arrivals (32)
constexpr uint32_t S_SE_RDY = 1;     // H4: StateEnc W2 ready (48)
constexpr uint32_t S_SE_FLAG = 2;    // Owners: StateEnc h_s landed
constexpr uint32_t S_XT_RDY = 3;     // H4: Owners ready for CB_XT (48)
constexpr uint32_t S_XT_FLAG = 4;    // Owners: CB_XT landed
constexpr uint32_t S_STAT_ARR = 5;   // H0: partial stats arrivals (48)
constexpr uint32_t S_MU_RDY = 6;     // H0: Owners ready for CB_MU (48)
constexpr uint32_t S_MU_FLAG = 7;    // Owners: CB_MU landed
constexpr uint32_t S_IN0_ARR = 8;    // H0: CB_IN0 arrivals (48)
constexpr uint32_t S_RDY_OWN = 9;    // H0: R_OWN ready for CB_IN0 (48)
constexpr uint32_t S_FLAG_OWN = 10;  // R_OWN: CB_IN0 landed
constexpr uint32_t S_RDY_64 = 25;    // H0: R_64 ready for CB_IN0 (64)
constexpr uint32_t S_FLAG_64 = 26;   // R_64: CB_IN0 landed
constexpr uint32_t S_RDY_96 = 27;    // H0: R_96 ready for CB_IN0 (96)
constexpr uint32_t S_FLAG_96 = 28;   // R_96: CB_IN0 landed
constexpr uint32_t S_RDY_DEC = 29;   // H0: R_DEC ready for CB_IN0 (32)
constexpr uint32_t S_FLAG_DEC = 30;  // R_DEC: CB_IN0 landed
constexpr uint32_t S_Q_ARR = 11;     // R_64: Q tiles arrived (even: 2, odd: 1)
constexpr uint32_t S_KV_RDY = 12;    // R_64 (0..31): twin 32+h ready for KV unicast
constexpr uint32_t S_KV_ARR = 13;    // R_64: KV arrived (even twin: 1, odd: 2)
constexpr uint32_t S_CTX_ARR = 14;   // H1: ctx arrivals (64)
constexpr uint32_t S_CTX_RDY = 15;   // H1: Owners ready for CB_CTX (48)
constexpr uint32_t S_CTX_FLAG = 16;  // Owners: CB_CTX landed
constexpr uint32_t S_FFH_ARR = 17;   // H2/H3: FF1 arrivals (48)
constexpr uint32_t S_FFH_RDY = 18;   // H2/H3: FF2 recipients ready (48)
constexpr uint32_t S_FFH_FLAG = 19;  // Workers: CB_FFH landed
constexpr uint32_t S_PART_RDY = 20;  // K1 core (48..95): Owner ready for CB_PART
constexpr uint32_t S_PART_ARR = 21;  // Owner (0..47): K1 partial landed in CB_PART
constexpr uint32_t S_DEC_ARR = 22;   // H4: proj_out_2 / dec1 arrivals (32)
constexpr uint32_t S_DEC_RDY = 23;   // H4: Owners 0..31 ready for dec_in (32)
constexpr uint32_t S_DEC_FLAG = 24;  // Owners 0..31: dec_in landed
constexpr uint32_t S_H2_DONE = 31;   // H3: H2 finished linked rown mcast -> safe for linked r16!
constexpr uint32_t S_SRC0 = 32;      // 32..39: mcast flag source words
constexpr uint32_t N_SYNC = 64;
constexpr uint32_t SYNC_BYTES = 1024;

// ---------------------------------------------------------------- roles
constexpr uint32_t R_WORK = 1 << 0;  // id 0..95 (ALL 96 compute workers)
constexpr uint32_t R_OWN = 1 << 1;   // id 0..47 (Owners: residual x, to_out, ActionEnc, StateEnc W2, FF2 K0)
constexpr uint32_t R_DEC = 1 << 2;   // id 0..31 (StateEnc W1, proj_out_2, ActionDec W1, even KV readers, odd Q)
constexpr uint32_t R_ATTN = 1 << 3;  // id 0..63 (Cross/Self Attention cores; even to_q)
constexpr uint32_t R_K1 = 1 << 4;    // id 48..95 (FF2 K1 half paired 1-to-1 with Owner id-48)
constexpr uint32_t R_H0 = 1 << 5;    // (10, 9): LN Stats + CB_IN0 Hub
constexpr uint32_t R_H1 = 1 << 6;    // (10, 8): Attention CTX Hub
constexpr uint32_t R_H2 = 1 << 7;    // (10, 7): FF Half-0 Hub
constexpr uint32_t R_H3 = 1 << 8;    // (10, 6): FF Half-1 Hub
constexpr uint32_t R_H4 = 1 << 9;    // (10, 5): Action IO / Decoder L2 / Euler Hub

// ---------------------------------------------------------------- per-core runtime args
constexpr uint32_t A_ROLE = 0;
constexpr uint32_t A_WID = 1;       // worker id 0..95 (0 for hubs/spares)
constexpr uint32_t A_MYX = 2;       // self NoC x, y
constexpr uint32_t A_MYY = 3;
constexpr uint32_t A_BANK = 4;      // NCRISC single-bank bfp8 stream bank (0..7)
constexpr uint32_t A_W8_OFF = 5;    // byte offset in bank
constexpr uint32_t A_W8_PAGES = 6;  // pages per denoising step
// Peer NoC coords for zero-lookup O(1) unicasts!
constexpr uint32_t A_PAIRX = 7;     // R_OWN: K1 twin (48+wid); R_K1: Owner twin (wid-48)
constexpr uint32_t A_PAIRY = 8;
constexpr uint32_t A_Q0X = 9;       // R_ATTN: even Q dst0 = (wid/2); odd Q dst = (32+wid) for 0..31, K/V dst0 = (wid%32) for 32..95
constexpr uint32_t A_Q0Y = 10;
constexpr uint32_t A_Q1X = 11;      // R_ATTN: even Q dst1 = (32 + wid/2); odd K/V dst1 = (32 + wid%32) for 32..95
constexpr uint32_t A_Q1Y = 12;
constexpr uint32_t A_KTX = 13;      // R_ATTN: 0..31 -> twin (32+wid); 32..63 -> twin (wid-32)
constexpr uint32_t A_KTY = 14;
constexpr uint32_t N_RT_ARGS = 15;

// ---------------------------------------------------------------- common runtime args
constexpr uint32_t C_H0_X = 0;
constexpr uint32_t C_H0_Y = 1;
constexpr uint32_t C_H1_X = 2;
constexpr uint32_t C_H1_Y = 3;
constexpr uint32_t C_H2_X = 4;
constexpr uint32_t C_H2_Y = 5;
constexpr uint32_t C_H3_X = 6;
constexpr uint32_t C_H3_Y = 7;
constexpr uint32_t C_H4_X = 8;
constexpr uint32_t C_H4_Y = 9;
// Multicast rectangles [x0, y0, x1, y1]
constexpr uint32_t C_RALL_X0 = 10;  // (0,0)..(10,9): all 110 cores (109 dests)
constexpr uint32_t C_ROWN_X0 = 14;  // (0,0)..(7,5): 48 Owners
constexpr uint32_t C_RDEC_X0 = 18;  // (0,0)..(7,3): 32 Owners 0..31
constexpr uint32_t C_R64_X0 = 22;   // (0,0)..(7,7): 64 Attn cores
constexpr uint32_t C_R100_X0 = 26;  // (0,0)..(9,9): all 96 Workers + 4 idle spares (1 single mcast!)
constexpr uint32_t C_R16_X0 = 30;   // (8,0)..(9,7): last 16 Workers (80..95) for H3
constexpr uint32_t C_R32B_X0 = 34;  // (0,6)..(7,9): K1 part A (48..79) for H3
// Buffer addresses
constexpr uint32_t C_CTRL = 38;     // 64B DRAM ctrl_buf [num_steps, dt_bits]
constexpr uint32_t C_W8 = 39;       // 8-bank bfp8 continuous weight arena
constexpr uint32_t C_BIAS = 40;     // [96 * 6 * 32, 32] bf16 compact biases
constexpr uint32_t C_ADA = 41;      // [48 * 34 * 32, 32] bf16 compact AdaLN + b2_step
constexpr uint32_t C_CONST = 42;    // [14 * 32, 32] bf16 constants
constexpr uint32_t C_STATE = 43;    // [32, 160] bf16 state
constexpr uint32_t C_SE_W1 = 44;    // [32 * 5 * 32, 32] bf16 StateEnc W1
constexpr uint32_t C_SE_W2 = 45;    // [48 * 32 * 32, 32] bf16 StateEnc W2
constexpr uint32_t C_AE_W1 = 46;    // [48 * 5 * 32, 32] bf16 ActionEnc W1
constexpr uint32_t C_POSEMB = 47;   // [48 * 2 * 32, 32] bf16 position_embedding
constexpr uint32_t C_DEC_W2 = 48;   // [32 * 5 * 32, 32] bf16 ActionDec W2 + b_dec2 [5]
constexpr uint32_t C_NOISE = 49;    // [64, 160] fp32 initial noise
constexpr uint32_t C_OUTMASK = 50;  // [64, 160] fp32 action row/dim mask
constexpr uint32_t C_CT_MSK = 51;   // [64, 64] bf16 cross_txt_mask
constexpr uint32_t C_SA_MSK = 52;   // [64, 64] bf16 self_mask
constexpr uint32_t C_KV_IMG = 53;   // [8*1792*32, 32] bf16 hoisted image cross K/V
constexpr uint32_t C_KV_TXT = 54;   // [8*256*32, 32] bf16 hoisted text cross K/V
constexpr uint32_t C_OUT = 55;      // [64, 160] fp32 denoised action_pred_normalized
constexpr uint32_t C_EPS_BLK = 56;  // 1e-5
constexpr uint32_t C_EPS_OUT = 57;  // 1e-6
constexpr uint32_t C_N_ALL = 58;    // total grid cores (110)
constexpr uint32_t N_COMMON_ARGS = 59;

// ---------------------------------------------------------------- compile-time args
constexpr uint32_t CT_ACC0 = 0;

}  // namespace gdx
