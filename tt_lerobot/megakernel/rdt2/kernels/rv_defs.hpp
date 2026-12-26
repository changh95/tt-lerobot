// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (RDT2_VISION) persistent megakernel:
//   - Folded PatchEmbed (608 -> 1280, bf16 input & weights, exact uint8->bf16!)
//   - 32L Qwen2.5-VL ViT (1536 rows = 8 bands x 6 rows, H=1280, 16 heads, HD=80->96 A|B|C 2D RoPE,
//     28 window-attention blocks + 4 full-attention blocks {7,15,23,31}, SwiGLU 3420->3520 = 11*10 tiles!)
//   - 100% L1-resident fp32 residual CB_XRES (96 KiB), bf16 L1_IN0 (480 KiB), and bfp8 H_own (64 KiB) ->
//     ZERO DRAM traffic for X, XN, and H across all 32 ViT blocks!
//   - 50/50 West/East bank-local depth-8 trid bfp8 weight streaming on Row 9 (WF_Y = 9)
//   - 2x2 Merger (ln_q -> RM [1536,1280] == [384,5120] -> mlp.0 5120->5120 exact erf GELU -> mlp.2 5120->3584 RM)
#pragma once
#include <cstdint>
#include "rdt2_common.hpp"

#ifndef RDT2_NCOL
#define RDT2_NCOL 11
#endif
#ifndef RDT2_EAST_X
#define RDT2_EAST_X 6
#endif

namespace rv {

constexpr uint32_t NCOL = RDT2_NCOL;
constexpr uint32_t EAST_X = RDT2_EAST_X;
static_assert(NCOL == 11 || NCOL == 12, "RDT2_VISION runs on 11x10 or 12x10");
static_assert(EAST_X >= 1 && EAST_X < NCOL, "Invalid EAST_X");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Qwen2.5-VL ViT constants (tiles)
constexpr uint32_t V_M = 48;         // 1512 patches padded to 1536 = 8 bands x 6 rows
constexpr uint32_t V_NB = 8;
constexpr uint32_t V_RPB = 6;
constexpr uint32_t V_KP = 19;        // 588 padded to 608
constexpr uint32_t V_D = 40;         // 1280 / 32
constexpr uint32_t V_HEADS = 16;
constexpr uint32_t V_HD = 3;         // 80 padded to 96
constexpr uint32_t V_DCTX = 48;      // 16 * 3
constexpr uint32_t V_NQKV = 144;     // 48 head units * 3
constexpr uint32_t V_I = 110;        // 3420 padded to 3520 (= 11 * 10 tiles!)
constexpr uint32_t V_L = 32;         // 32 ViT blocks
constexpr uint32_t FULL_MASK = (1u << 7) | (1u << 15) | (1u << 23) | (1u << 31);

// Merger constants (384 rows = 6 bands x 2 rows)
constexpr uint32_t M_M = 12;         // 384 / 32
constexpr uint32_t M_NB = 6;
constexpr uint32_t M_RPB = 2;
constexpr uint32_t M_D = 160;        // 5120 / 32 (= 40 quads of ct=4)
constexpr uint32_t M_OUT = 112;      // 3584 / 32 (= 28 quads of ct=4)

// Attention geometry: 96 cores = 16 heads x 6 query-row groups of 8 query tiles each
constexpr uint32_t ATT_G = 6;
constexpr uint32_t ATT_QR = 8;       // 48 / 6 = 8 query tiles per core
constexpr uint32_t ATT_NCORES = V_HEADS * ATT_G;  // 96 <= 99 (y = 0..8)
constexpr uint32_t FULL_CH = 6;      // 48 / 8 = 6 chunks of 8 key tiles
constexpr uint32_t FULL_KC = 8;
constexpr uint32_t KSPAN_MAX = 5;    // max key tiles per window query tile
constexpr uint32_t W_DEPTH = 8;      // depth-8 trid on WF_Y = 9

// ------------------------------------------------------------------ Proportional West/East column split
constexpr FORCE_INLINE uint32_t west_groups(uint32_t total) {
    return (total * EAST_X + (NCOL >> 1)) / NCOL;
}
constexpr FORCE_INLINE uint32_t split_we_n(uint32_t total, uint32_t x) {
    const uint32_t w = west_groups(total);
    if (x < EAST_X) {
        return w / EAST_X + ((x < (w % EAST_X)) ? 1u : 0u);
    }
    const uint32_t e = total - w, ne = NCOL - EAST_X, lx = x - EAST_X;
    return e / ne + ((lx < (e % ne)) ? 1u : 0u);
}
constexpr FORCE_INLINE uint32_t split_we_0(uint32_t total, uint32_t x) {
    const uint32_t w = west_groups(total);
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
    for (uint32_t c = x0; c < x; ++c) {
        sl += (split_we_n(total, c) * nq + 3u) >> 2;
    }
    return sl;
}

// ------------------------------------------------------------------ Matmul phase IDs
constexpr uint32_t MM_PATCH = 0;   // K=19 (pc=19, nq=1), N=40 (ct=1), bf16 w & in0, rpb=6, NB=8
constexpr uint32_t MM_QKV   = 1;   // K=40 (pc=40, nq=1), N=48*3 (48 head units, ct=1 x 3), bfp8 w & in0 (43.5 KiB bursts!)
constexpr uint32_t MM_O     = 2;   // K=48 (pc=48, nq=1), N=40 (ct=1), bfp8 w & in0 (52.2 KiB bursts!)
constexpr uint32_t MM_GU    = 3;   // K=40 (pc=40, nq=1), N=110 (ct=2 [up,gate], rp=3x2, ZERO G_TMP, 87 KiB bursts!)
constexpr uint32_t MM_DOWN  = 4;   // K=110 (pc=55, nq=2), N=40 (ct=1), bfp8 w & in0 (59.8 KiB bursts, 5.5x fewer pages!)
constexpr uint32_t MM_M0    = 5;   // K=160 (pc=16, nq=10), N=160 (40 quads, ct=4), bfp8 w, bf16 in0, rpb=2, NB=6
constexpr uint32_t MM_M2    = 6;   // K=160 (pc=16, nq=10), N=112 (28 quads, ct=4), bfp8 w, bf16 in0, rpb=2, NB=6

struct MmSpec {
    uint32_t ng, p0, np, sub, kt, piece, nq, ct, rpb, nb;
    uint32_t w_slots, pb, slot0, arena_off, dst_off;
    bool w_bf16;
};

// Arena offsets for per-block 8-bank bfp8 weight tensor C_WV0 + l:
//   [MM_QKV (ng=144, pc=20, nq=2, ct=1) | MM_O (ng=40, pc=12, nq=4, ct=1) |
//    MM_GU  (ng=220, pc=20, nq=2, ct=1) | MM_DOWN (ng=40, pc=10, nq=11, ct=1)]
// Note: we pass exact per-op byte offsets via compile-time args (CT_OFF_QKV..CT_OFF_M2) so host & kernels never disagree!

// ------------------------------------------------------------------ Circular buffers (0..26, strict 1P/1C!)
// Dynamic CBs re-pointed into CB_ARENA (0..19):
constexpr uint32_t CB_IN0   = 0;   // bf16 in0 (PatchEmbed, QKV, GU, Merger M0/M2)
constexpr uint32_t CB_IN08  = 1;   // bfp8 in0 (O, DOWN)
constexpr uint32_t CB_W8    = 2;   // bfp8 weight ring (NCRISC -> UNPACK)
constexpr uint32_t CB_W16   = 3;   // bf16 weight ring (PatchEmbed, NCRISC -> UNPACK)
constexpr uint32_t CB_BIAS  = 4;   // bf16 row-0 bias / gamma tile (BRISC -> UNPACK)
constexpr uint32_t CB_O16   = 5;   // bf16 output (TRISC -> BRISC)
constexpr uint32_t CB_O8    = 6;   // bfp8 output (TRISC -> BRISC)
constexpr uint32_t CB_STAT  = 7;   // fp32 local 6-tile sq_sum (TRISC -> BRISC)
constexpr uint32_t CB_R     = 8;   // fp32 11-way gathered sq_sum (BRISC -> UNPACK)
constexpr uint32_t CB_SCR   = 9;   // fp32 rstd / temp scratch (TRISC internal)
constexpr uint32_t CB_QKV_R = 10;  // bf16 raw 6x3 head tiles before A|B|C RoPE (TRISC internal)
constexpr uint32_t CB_G_TMP = 11;  // bf16 6-tile silu(gate) temp in GU (TRISC internal)
constexpr uint32_t CB_Q8    = 12;  // bfp8 attn Q (BRISC -> UNPACK)
constexpr uint32_t CB_KV8   = 13;  // bfp8 attn K|V (BRISC -> UNPACK)
constexpr uint32_t CB_MSK   = 14;  // bf16 attn window masks (BRISC -> UNPACK)
constexpr uint32_t CB_SS    = 15;  // bf16 attn scores / P (TRISC internal)
constexpr uint32_t CB_M     = 16;  // bf16 attn row max (TRISC internal)
constexpr uint32_t CB_PL    = 17;  // fp32 UnpackToDestFp32 attn row sum l (TRISC internal)
constexpr uint32_t CB_OP    = 18;  // bf16 attn chunk O (TRISC internal)
constexpr uint32_t CB_OACC  = 19;  // fp32 UnpackToDestFp32 full-attn running O & m/l merge (TRISC internal)
// Static permanent CBs (20..26, never re-pointed):
constexpr uint32_t CB_CONST = 20;  // bf16 5 tiles: [ONES, IDENT, ZERO, ROPE_P, FMASK]
constexpr uint32_t CB_SYNC  = 21;  // raw 1024 B: sync words
constexpr uint32_t CB_XRES  = 22;  // fp32 24 tiles (96 KiB, UnpackToDestFp32): permanent L1 residual!
constexpr uint32_t CB_ROPE  = 23;  // bf16 30 tiles (60 KiB): permanent 6 rows x [cos_ab, -sin_ab, +sin_ab, cos_c, sin_c_s]
constexpr uint32_t CB_GAM   = 24;  // raw 16,640 B: permanent 65 norms x 4 cols x 64 B bf16 gamma vectors!
constexpr uint32_t CB_HOWN  = 25;  // bfp8 60 tiles (64 KiB): permanent 6 rows x 10 cols SwiGLU H_own!
constexpr uint32_t CB_ARENA = 26;  // raw 921,600 B (900 KiB): contiguous dynamic scratch arena
constexpr uint32_t N_CBS    = 27;

// ------------------------------------------------------------------ L1 Arena Offsets (within 921,600 B CB_ARENA)
constexpr uint32_t ARENA_BYTES      = 921600;   // 900 KiB (multiple of 2048 & 4096)
constexpr uint32_t FEED_SLOT_STRIDE = 88064;    // >= 80 * 1088 = 87,040 B (8 slots = 704,512 B <= 921,600 B on Row 9!)

// Permanent-in-op IN0 region at CB_ARENA + 0:
//   - PATCH:    6 x 19 bf16  = 233,472 B (0..233,472)
//   - QKV / GU: 6 x 40 bfp8  = 261,120 B (0..261,120)
//   - O:        6 x 48 bfp8  = 313,344 B (0..313,344)
//   - DOWN:     6 x 110 bfp8 = 718,080 B (0..718,080) -> W8 ring (3x59.8K) sits at 720,896..900,416!
//   - M0 / M2:  2 x 160 bf16 = 655,360 B (0..655,360) -> W8 ring (3x69.6K) sits at 659,456..868,352!
constexpr uint32_t L1_IN0        = 0;
constexpr uint32_t L1_W_PATCH    = 237568;  // 2 * 19 * 2048 = 77,824 B  (237,568..315,392)
constexpr uint32_t L1_W_QKV      = 266240;  // 6 * 40 * 1088 = 261,120 B (266,240..527,360)
constexpr uint32_t L1_W_O        = 315392;  // 4 * 48 * 1088 = 208,896 B (315,392..524,288)
constexpr uint32_t L1_W_GU       = 266240;  // 6 * 80 * 1088 = 522,240 B (266,240..788,480; 3 full quads contiguous!)
constexpr uint32_t L1_W_DOWN     = 720896;  // 3 * 55 * 1088 = 179,520 B (720,896..900,416)
constexpr uint32_t L1_W_MERG     = 659456;  // 3 * 64 * 1088 = 208,896 B (659,456..868,352)

// Fused RMSNorm stat & exchange region (L1_RMS_STAT at 536,576 is strictly disjoint from W_PATCH, W_O, & W_DOWN;
// L1_RMS_R at 266,240 runs strictly AFTER mbar and is strictly above bfp8 XN[0..261,120]!):
constexpr uint32_t L1_RMS_R      = 266240;  // 66 * 4096 = 270,336 B (266,240..536,576)
constexpr uint32_t L1_RMS_STAT   = 536576;  // 6 * 4096  = 24,576 B  (536,576..561,152)
constexpr uint32_t L1_RMS_SCR    = 561152;  // 6 * 4096  = 24,576 B  (561,152..585,728)
constexpr uint32_t L1_RMS_O16    = 585728;  // 24 * 2048 = 49,152 B  (585,728..634,880)

// Aux scratch during QKV / GU / Merger (strictly disjoint from active W ring & permanent L1_BIAS!):
constexpr uint32_t L1_QKV_RAW    = 528384;  // 18 * 2048 = 36,864 B  (528,384..565,248)
constexpr uint32_t L1_QKV_O8     = 565248;  // 36 * 1088 = 39,168 B  (565,248..604,416)
constexpr uint32_t L1_G_TMP      = 614400;  // 6 * 2048  = 12,288 B  (614,400..626,688, above W_QKV & W_GU!)
constexpr uint32_t L1_MERG_O16   = 868352;  // 16 * 2048 = 32,768 B  (868,352..901,120)

// Permanently zeroed 8-tile L1_BIAS & 4 KiB bias staging strictly ABOVE ALL W rings (max W end = 900,416)!
constexpr uint32_t L1_BIAS       = 901120;  // 8 * 2048  = 16,384 B  (901,120..917,504, NEVER overwritten!)
constexpr uint32_t L1_BV_STAGE   = 917504;  // 4,096 B   (64 bias vecs; 917,504..921,600 -> EXACT 900 KiB!)

// Attention scratch inside CB_ARENA (0..901,120 is 100% free during W_ATTN; CB_MSK is permanent static 64 KiB!):
constexpr uint32_t L1_ATT_Q8     = 0;       // 24 * 1088 = 26,112 B
constexpr uint32_t L1_ATT_KV8    = 28672;   // 96 * 1088 = 104,448 B (window <= 72, full 2x48 = 96)
constexpr uint32_t L1_ATT_SS     = 217088;  // 16 * 2048 = 32,768 B
constexpr uint32_t L1_ATT_M      = 249856;  // 4 * 2048  = 8,192 B
constexpr uint32_t L1_ATT_PL     = 258048;  // 4 * 4096  = 16,384 B
constexpr uint32_t L1_ATT_OP     = 274432;  // 12 * 2048 = 24,576 B
constexpr uint32_t L1_ATT_OACC   = 299008;  // 24 * 4096 = 98,304 B (299,008..397,312)
constexpr uint32_t L1_ATT_O8     = 401408;  // 24 * 1088 = 26,112 B (401,408..427,520)
constexpr uint32_t L1_ATT_D      = 430080;  // 4 * 2048  = 8,192 B  (430,080..438,272)
constexpr uint32_t L1_FA_O8      = 790528;  // 24 * 1088 = 26,112 B (full-attn CB_O8)

// ------------------------------------------------------------------ Sync words (64 x 16 B = 1,024 B)
constexpr uint32_t STRIDE     = 16;
constexpr uint32_t S_GO       = 0;
constexpr uint32_t S_ARR      = 1;
constexpr uint32_t S_NCDONE   = 2;
constexpr uint32_t S_MARR     = 3;
constexpr uint32_t S_MGO      = 4;
constexpr uint32_t S_WF_PROD  = 5;
constexpr uint32_t S_WF_CONS  = 6;
constexpr uint32_t S_W_VAL    = 7;
constexpr uint32_t S_RTOK     = 8;   // NoC-1 right-to-left row token
constexpr uint32_t S_SRC_GO   = 9;
constexpr uint32_t S_SRC_MGO  = 10;
constexpr uint32_t S_SRC_RX   = 11;
constexpr uint32_t S_SRC_W0   = 12;  // 12..19 (8 slots for pipelined weight mcast flags)
constexpr uint32_t S_W_RDY0   = 20;  // 20..27 (8 bands)
constexpr uint32_t S_RX0      = 28;  // 28..39 (12 cols RMSNorm stat arrivals)
constexpr uint32_t S_RTOK0    = 40;  // NoC-0 left-to-right row token (Dual-NoC row mcast!)
constexpr uint32_t S_SRC_RX0  = 41;  // NoC-0 RMSNorm stat flag source
constexpr uint32_t S_RMS_S    = 42;  // BRISC -> local NCRISC: CB_STAT ready after mbar
constexpr uint32_t S_RMS_O    = 43;  // BRISC -> local NCRISC: CB_O8 ready for West mcast
constexpr uint32_t S_ATT_GO   = 44;  // BRISC -> local NCRISC: W_ATTN K-read start
constexpr uint32_t S_ATT_PTR  = 45;  // BRISC -> local NCRISC: W_ATTN kvb destination address
constexpr uint32_t S_ATT_K    = 46;  // NCRISC -> local BRISC: W_ATTN K-read complete
constexpr uint32_t S_WORDS    = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// Compact bias table C_BVEC: per block l in 0..31:
//   [b_qkv(144) | b_proj(40) | b_gate(110) | b_up(110) | b_down(40)] = 444 vectors of 64B (32 bf16)!
// Plus prologue/epilogue after block 31 (base = 32 * 444 = 14,208):
//   [b_pe(40) | b_m0(160) | b_m2(112)] = 312 vectors -> total 14,520 vectors of 64B (= 929 KB in DRAM)!
constexpr uint32_t BV_QKV   = 0;
constexpr uint32_t BV_O     = 144;
constexpr uint32_t BV_GATE  = 184;
constexpr uint32_t BV_UP    = 294;
constexpr uint32_t BV_DOWN  = 404;
constexpr uint32_t BV_BLK   = 444;
constexpr uint32_t BV_PE    = V_L * BV_BLK;         // 14,208
constexpr uint32_t BV_M0    = BV_PE + V_D;          // 14,248
constexpr uint32_t BV_M2    = BV_M0 + M_D;          // 14,408

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_EPS_V     = 0;   // f32_bits(1e-6)
constexpr uint32_t CT_INV_VD    = 1;   // f32_bits(1.0 / 1280.0)
constexpr uint32_t CT_OFF_O     = 2;   // byte offset of MM_O inside per-block arena
constexpr uint32_t CT_OFF_GU    = 3;   // byte offset of MM_GU inside per-block arena
constexpr uint32_t CT_OFF_DOWN  = 4;   // byte offset of MM_DOWN inside per-block arena
constexpr uint32_t CT_OFF_M2    = 5;   // byte offset of MM_M2 inside merger arena
constexpr uint32_t CT_B0        = 6;   // 6..9: west DRAM bank IDs
constexpr uint32_t CT_B4        = 10;  // 10..13: east DRAM bank IDs
constexpr uint32_t CT_ACC_TILE  = 14;  // TensorAccessorArgs for TILE DRAM buffers
constexpr uint32_t CT_ACC_RM    = 15;  // TensorAccessorArgs for RM DRAM buffers (1 CTA after CT_ACC_TILE!)

// ------------------------------------------------------------------ Per-core runtime args (NCRISC & BRISC)
constexpr uint32_t R_X       = 0;
constexpr uint32_t R_Y       = 1;
constexpr uint32_t R_LIN     = 2;
constexpr uint32_t R_WFX     = 3;
constexpr uint32_t R_WFY     = 4;
constexpr uint32_t R_HUBX    = 5;
constexpr uint32_t R_HUBY    = 6;
constexpr uint32_t R_COLX    = 7;
constexpr uint32_t R_ROWX0   = 8;
constexpr uint32_t R_ROWX1   = 9;
constexpr uint32_t R_GX0     = 10;
constexpr uint32_t R_GY0     = 11;
constexpr uint32_t R_GX1     = 12;
constexpr uint32_t R_GY1     = 13;
constexpr uint32_t R_NOCY0   = 14;  // 14..23 (10 rows)
// Attention run metadata for lin < 96:
constexpr uint32_t R_WK0     = 24;  // union window key span [wk0, wk1)
constexpr uint32_t R_WK1     = 25;
constexpr uint32_t R_QSP0    = 26;  // 26..33: per local q tile (0..7): k0 | (k1 << 8) | (mbase << 16)
constexpr uint32_t R_N       = 34;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_PIX      = 0;   // bf16 TILE [1536, 608] input patches (window order, raw 0..255 exact bf16!)
constexpr uint32_t C_QKV      = 1;   // bfp8 TILE scratch [48*48, 96]: page ((u*48 + r)*3 + d)
constexpr uint32_t C_CTX      = 2;   // bfp8 TILE scratch [1536, 1536]: page (r*48 + h*3 + d)
constexpr uint32_t C_LNQ_OUT  = 3;   // bf16 TILE scratch [1536, 1280]: merger.ln_q output
constexpr uint32_t C_MERG_IN  = 4;   // bf16 TILE scratch [384, 5120]: 2x2 repacked merger input
constexpr uint32_t C_MERG_H   = 5;   // bf16 TILE scratch [384, 5120]: merger.mlp.0 GELU output
constexpr uint32_t C_M2_TILE  = 6;   // bf16 TILE scratch [384, 3584]: merger.mlp.2 TILE output
constexpr uint32_t C_IMG_OUT  = 7;   // bf16 RM output [384, 3584] (consumed by Stage 2 RDT2_PREFIX!)
constexpr uint32_t C_ROPE     = 8;   // bf16 TILE [48*5, 32]: page r*5 + {0..4}
constexpr uint32_t C_MASK     = 9;   // bf16 TILE [N_mask, 32]: window attention masks
constexpr uint32_t C_GAM      = 10;  // bf16 RM [65*40, 32]: 64B compact norm weights
constexpr uint32_t C_BVEC     = 11;  // bf16 RM [14520, 32]: 64B compact biases
constexpr uint32_t C_CONST    = 12;  // bf16 TILE [32, 5*32]: [ONES, IDENT, ZERO, ROPE_P, FMASK]
constexpr uint32_t C_WPATCH   = 13;  // 8-bank bf16 PatchEmbed arena
constexpr uint32_t C_WMERG    = 14;  // 8-bank bfp8 Merger arena [M0 | M2]
constexpr uint32_t C_WV0      = 15;  // 15..46: 32 per-block 8-bank bfp8 arenas [QKV | O | GU | DOWN]
constexpr uint32_t C_NOCX0    = 47;  // 47..58: NoC x of logical column 0..NCOL-1
constexpr uint32_t C_N        = 47 + NCOL;

// Helper to construct MmSpec identically across NCRISC, BRISC, TRISC
FORCE_INLINE MmSpec mm_spec(uint32_t which, uint32_t x, uint32_t off_o, uint32_t off_gu, uint32_t off_dn, uint32_t off_m2) {
    MmSpec s{};
    s.sub = 1;
    switch (which) {
        case MM_PATCH:
            s.ng = V_D; s.kt = V_KP; s.piece = 19; s.ct = 1; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 2; s.arena_off = 0; s.dst_off = L1_W_PATCH; s.w_bf16 = true;
            break;
        case MM_QKV:
            s.ng = 3 * V_HEADS; s.sub = V_HD; s.kt = V_D; s.piece = 40; s.ct = 1; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 6; s.arena_off = 0; s.dst_off = L1_W_QKV; s.w_bf16 = false;
            break;
        case MM_O:
            s.ng = V_D; s.kt = V_DCTX; s.piece = 48; s.ct = 1; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 4; s.arena_off = off_o; s.dst_off = L1_W_O; s.w_bf16 = false;
            break;
        case MM_GU:
            s.ng = V_I; s.sub = 1; s.kt = V_D; s.piece = 40; s.ct = 2; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 6; s.arena_off = off_gu; s.dst_off = L1_W_GU; s.w_bf16 = false;
            break;
        case MM_DOWN:
            s.ng = V_D; s.kt = V_I; s.piece = 55; s.ct = 1; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 3; s.arena_off = off_dn; s.dst_off = L1_W_DOWN; s.w_bf16 = false;
            break;
        case MM_M0:
            s.ng = M_D / 4; s.kt = M_D; s.piece = 16; s.ct = 4; s.rpb = M_RPB; s.nb = M_NB;
            s.w_slots = 3; s.arena_off = 0; s.dst_off = L1_W_MERG; s.w_bf16 = false;
            break;
        default:  // MM_M2
            s.ng = M_OUT / 4; s.kt = M_D; s.piece = 16; s.ct = 4; s.rpb = M_RPB; s.nb = M_NB;
            s.w_slots = 3; s.arena_off = off_m2; s.dst_off = L1_W_MERG; s.w_bf16 = false;
            break;
    }
    s.nq = s.kt / s.piece;
    s.p0 = split_we_0(s.ng, x);
    s.np = split_we_n(s.ng, x);
    s.pb = s.ct * s.piece * (s.w_bf16 ? rdt2::T16 : rdt2::T8);
    s.slot0 = col_slot0(s.ng, s.sub * s.nq, x);
    return s;
}

}  // namespace rv
