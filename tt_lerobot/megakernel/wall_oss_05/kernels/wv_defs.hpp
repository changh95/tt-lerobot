// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (W05_VISION) persistent megakernel for Wall-OSS-0.5:
//   - Folded PatchEmbed (608 -> 1280, bf16 input & weights, exact uint8->bf16!)
//   - 32L Qwen2.5-VL-3B ViT on 2x 448x448 cameras (2048 window-order patches = 64 exact row tiles =
//     8 bands x 8 rows/band; ZERO padding rows, ZERO partial windows, ZERO attention mask tiles!)
//   - 100% DST fill (8/8 tiles) across PATCH, QKV, O, GU, DOWN0, DOWN1, M0, M2!
//   - 100% L1-resident fp32 residual CB_XRES (128 KiB) & bfp8 H_own (85 KiB) with 2-Half W_DOWN ->
//     ZERO DRAM traffic for X, XN, and H across all 32 ViT blocks!
//   - 2x2 Merger (ln_q -> [16, 160] -> mlp.0 5120->5120 exact erf GELU -> mlp.2 5120->2048 RM [512, 2048])
#pragma once
#include <cstdint>
#include "w05_common.hpp"

#ifndef W05_NCOL
#define W05_NCOL 11
#endif
#ifndef W05_EAST_X
#define W05_EAST_X 6
#endif

namespace wv {

constexpr uint32_t NCOL = W05_NCOL;
constexpr uint32_t EAST_X = W05_EAST_X;
static_assert(NCOL == 11 || NCOL == 12, "W05_VISION runs on 11x10 or 12x10");
static_assert(EAST_X >= 1 && EAST_X < NCOL, "Invalid EAST_X");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Qwen2.5-VL-3B ViT constants (tiles)
constexpr uint32_t V_M_CAM = 32;     // 1024 patches/camera (exact 16 windows x 2 tiles!)
constexpr uint32_t V_M = 64;         // 2048 patches total = 8 bands x 8 rows/band
constexpr uint32_t V_NB = 8;
constexpr uint32_t V_RPB = 8;
constexpr uint32_t V_KP = 19;        // 588 padded to 608
constexpr uint32_t V_D = 40;         // 1280 / 32
constexpr uint32_t V_HEADS = 16;
constexpr uint32_t V_HD = 3;         // 80 padded to 96 (A|B|C)
constexpr uint32_t V_DCTX = 48;      // 16 * 3
constexpr uint32_t V_NQKV = 144;     // 48 head units * 3
constexpr uint32_t V_I = 110;        // 3420 padded to 3520 (= 11 * 10 exact!)
constexpr uint32_t V_L = 32;         // 32 ViT blocks
constexpr uint32_t FULL_MASK = (1u << 7) | (1u << 15) | (1u << 23) | (1u << 31);

// Merger constants (512 rows = 8 bands x 2 rows/band)
constexpr uint32_t M_M = 16;         // 512 / 32
constexpr uint32_t M_NB = 8;
constexpr uint32_t M_RPB = 2;
constexpr uint32_t M_D = 160;        // 5120 / 32 (= 40 quads of ct=4)
constexpr uint32_t M_OUT = 64;       // 2048 / 32 (= 16 quads of ct=4)

// Attention geometry: 96 cores = 2 cameras x 16 heads x 3 query-row groups (10, 10, 12 rows!)
constexpr uint32_t ATT_G = 3;
constexpr uint32_t ATT_NCORES = 2 * V_HEADS * ATT_G;  // 96 <= 99 (y = 0..8)
constexpr uint32_t FULL_CH = 4;      // 32 / 8 = 4 chunks of 8 key tiles per camera!
constexpr uint32_t FULL_KC = 8;
constexpr uint32_t W_DEPTH = 8;      // depth-8 trid on Row 9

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

constexpr uint32_t V_DN_K0 = split_we_0(V_I, 5);  // 50 on 11x10 (cols 0..4)
constexpr uint32_t V_DN_K1 = V_I - V_DN_K0;       // 60 on 11x10 (cols 5..10)

// ------------------------------------------------------------------ Matmul phase IDs
constexpr uint32_t MM_PATCH = 0;  // K=19 (pc=19, nq=1), N=40 (ct=1), bf16 w & in0, rpb=8, NB=8
constexpr uint32_t MM_QKV   = 1;  // K=40 (pc=40, nq=1), N=48*3 (sub=3, ct=1), bfp8 w & in0
constexpr uint32_t MM_O     = 2;  // K=48 (pc=48, nq=1), N=40 (ct=1), bfp8 w & in0
constexpr uint32_t MM_GU    = 3;  // K=40 (pc=40, nq=1), N=110 (ct=2 [up,gate], rp=4x2), bfp8 w & in0
constexpr uint32_t MM_DOWN0 = 4;  // K=K0 (pc=K0, nq=1), N=40 (ct=1), bfp8 w & in0 (Half 0!)
constexpr uint32_t MM_DOWN1 = 5;  // K=K1 (pc=K1, nq=1), N=40 (ct=1), bfp8 w & in0 (Half 1!)
constexpr uint32_t MM_M0    = 6;  // K=160 (pc=16, nq=10), N=160 (40 quads, ct=4), bfp8 w, bf16 in0, rpb=2, NB=8
constexpr uint32_t MM_M2    = 7;  // K=160 (pc=16, nq=10), N=64  (16 quads, ct=4), bfp8 w, bf16 in0, rpb=2, NB=8

struct MmSpec {
    uint32_t ng, p0, np, sub, kt, piece, nq, ct, rpb, nb;
    uint32_t w_slots, pb, slot0, arena_off, dst_off;
    bool w_bf16;
};

// ------------------------------------------------------------------ Circular buffers (0..25, strict 1P/1C!)
// Dynamic CBs re-pointed into CB_ARENA (0..18):
constexpr uint32_t CB_IN0   = 0;   // bf16 in0 (PatchEmbed, Merger M0/M2)
constexpr uint32_t CB_IN08  = 1;   // bfp8 in0 (QKV, O, GU, DOWN0, DOWN1)
constexpr uint32_t CB_W8    = 2;   // bfp8 weight ring (NCRISC -> UNPACK)
constexpr uint32_t CB_W16   = 3;   // bf16 weight ring (PatchEmbed, NCRISC -> UNPACK)
constexpr uint32_t CB_BIAS  = 4;   // bf16 row-0 bias / gamma tile (BRISC -> UNPACK)
constexpr uint32_t CB_O16   = 5;   // bf16 output (TRISC -> BRISC)
constexpr uint32_t CB_O8    = 6;   // bfp8 output (TRISC -> BRISC)
constexpr uint32_t CB_STAT  = 7;   // fp32 local 8-tile sq_sum (TRISC -> BRISC)
constexpr uint32_t CB_R     = 8;   // fp32 11-way gathered sq_sum (NCRISC -> UNPACK)
constexpr uint32_t CB_SCR   = 9;   // fp32 temp scratch
constexpr uint32_t CB_QKV_R = 10;  // bf16 raw 8x3 head tiles before RoPE / full-attn P (TRISC internal)
constexpr uint32_t CB_G_TMP = 11;  // bf16 8-tile C@P_ROPE / full-attn merge weights (TRISC internal)
constexpr uint32_t CB_Q8    = 12;  // bfp8 attn Q (BRISC -> UNPACK)
constexpr uint32_t CB_KV8   = 13;  // bfp8 attn K|V (BRISC -> UNPACK)
constexpr uint32_t CB_SS    = 14;  // bf16 attn scores / P (TRISC internal)
constexpr uint32_t CB_M     = 15;  // bf16 attn row max / RMS rstd (TRISC internal)
constexpr uint32_t CB_PL    = 16;  // fp32 UnpackToDestFp32 attn row sum l (TRISC internal)
constexpr uint32_t CB_OP    = 17;  // bf16 attn chunk O (TRISC internal)
constexpr uint32_t CB_OACC  = 18;  // fp32 Default-mode FPU alias of CB_XRES (TRISC internal)
// Static permanent CBs (19..25, never re-pointed):
constexpr uint32_t CB_CONST = 19;  // bf16 4 tiles: [ONES, IDENT, ZERO, ROPE_P]
constexpr uint32_t CB_SYNC  = 20;  // raw 1,024 B: sync words
constexpr uint32_t CB_XRES  = 21;  // fp32 32 tiles (128 KiB, UnpackToDestFp32): permanent L1 residual!
constexpr uint32_t CB_ROPE  = 22;  // bf16 40 tiles (80 KiB): permanent 8 rows x [cos_ab, -sin_ab, +sin_ab, cos_c, sin_c_s]
constexpr uint32_t CB_GAM   = 23;  // raw 16,640 B: permanent 65 norms x 4 cols x 64 B bf16 gamma vectors!
constexpr uint32_t CB_HOWN  = 24;  // bfp8 80 tiles (85 KiB): permanent 8 rows x 10 cols SwiGLU H_own!
constexpr uint32_t CB_ARENA = 25;  // raw 921,600 B (900 KiB): contiguous dynamic scratch arena
constexpr uint32_t N_CBS    = 26;

// ------------------------------------------------------------------ L1 Arena Offsets (within 921,600 B = 900 KiB)
constexpr uint32_t ARENA_BYTES      = 921600;
constexpr uint32_t FEED_SLOT_STRIDE = 88064;    // >= 80 * 1088 = 87,040 B (8 slots = 704,512 B <= 921,600 B on Row 9!)

constexpr uint32_t L1_IN0        = 0;        // PATCH: 311K | QKV/GU(bf16): 655K | O: 418K | DOWN0: 435K | DOWN1: 522K | MERG: 655K
constexpr uint32_t L1_W_PATCH    = 311296;   // 2 * 19 * 2048 = 77,824 B  (311,296..389,120)
constexpr uint32_t L1_W_QKV      = 659456;   // 2 * 40 * 1088 = 87,040 B  (659,456..746,496)
constexpr uint32_t L1_W_O        = 421888;   // 4 * 48 * 1088 = 208,896 B (421,888..630,784)
constexpr uint32_t L1_W_GU       = 659456;   // 2 * 80 * 1088 = 174,080 B (659,456..833,536)
constexpr uint32_t L1_W_DOWN0    = 438272;   // 4 * 50 * 1088 = 217,600 B (438,272..655,872)
constexpr uint32_t L1_W_DOWN1    = 524288;   // 4 * 60 * 1088 = 261,120 B (524,288..785,408)
constexpr uint32_t L1_W_MERG     = 659456;   // 3 * 64 * 1088 = 208,896 B (659,456..868,352)

// Fused RMSNorm scratch (CB_R at 0..360K runs between mbar#1 and fast row_bar, strictly before CB_O16 mcast!)
constexpr uint32_t L1_RMS_R      = 0;        // 8 * 11 * 4096 = 360,448 B (0..360,448)
constexpr uint32_t L1_RMS_O16    = 659456;   // 32 * 2048     = 65,536 B  (659,456..724,992)
constexpr uint32_t L1_RMS_STAT   = 790528;   // 8 * 4096      = 32,768 B  (790,528..823,296)
constexpr uint32_t L1_RMS_SCR    = 823296;   // 8 * 2048      = 16,384 B  (823,296..839,680)

// QKV / Merger aux scratch (disjoint from active W rings & L1_BIAS!)
constexpr uint32_t L1_QKV_RAW    = 749568;   // 24 * 2048 = 49,152 B (749,568..798,720)
constexpr uint32_t L1_QKV_O8     = 798720;   // 48 * 1088 = 52,224 B (798,720..850,944)
constexpr uint32_t L1_G_TMP      = 851968;   // 8 * 2048  = 16,384 B (851,968..868,352)
constexpr uint32_t L1_MERG_O16   = 868352;   // 16 * 2048 = 32,768 B (868,352..901,120)

// Permanently zeroed 8-tile L1_BIAS & 4 KiB staging strictly above ALL W rings!
constexpr uint32_t L1_BIAS       = 901120;   // 8 * 2048 = 16,384 B (901,120..917,504, NEVER overwritten!)
constexpr uint32_t L1_BV_STAGE   = 917504;   // 4,096 B  (917,504..921,600 -> EXACT 900 KiB!)

// Attention scratch inside CB_ARENA (0..901,120 is 100% free during W_ATTN!)
constexpr uint32_t L1_ATT_Q8     = 0;        // max 36 * 1088 = 39,168 B (0..39,168)
constexpr uint32_t L1_ATT_KV8    = 40960;    // window: 72 * 1088 = 78K; full: 96 * 1088 = 104,448 B (40,960..145,408)
// Window attention scratch:
constexpr uint32_t L1_WIN_SS     = 147456;   // 6 * 2048 = 12,288 B
constexpr uint32_t L1_WIN_M      = 159744;   // 2 * 2048 = 4,096 B
constexpr uint32_t L1_WIN_OP     = 163840;   // 4 * 2048 = 8,192 B
constexpr uint32_t L1_WIN_O8     = 172032;   // 36 * 1088 = 39,168 B
// Full attention scratch (4 chunks x max 12 rows):
constexpr uint32_t L1_FA_SS      = 147456;   // 32 * 2048 = 65,536 B (147,456..212,992)
constexpr uint32_t L1_FA_M       = 212992;   // 48 * 2048 = 98,304 B (212,992..311,296)
constexpr uint32_t L1_FA_PL      = 311296;   // 48 * 4096 = 196,608 B (311,296..507,904)
constexpr uint32_t L1_FA_OP      = 507904;   // 144 * 2048 = 294,912 B (507,904..802,816)
constexpr uint32_t L1_FA_O8      = 802816;   // 36 * 1088 = 39,168 B (802,816..841,984)
constexpr uint32_t L1_FA_D       = 843776;   // 4 * 2048  = 8,192 B  (843,776..851,968)
constexpr uint32_t L1_FA_P       = 851968;   // 16 * 2048 = 32,768 B (851,968..884,736)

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
constexpr uint32_t S_HTOK     = 9;   // NoC-1 H-half token
constexpr uint32_t S_SRC_GO   = 10;
constexpr uint32_t S_SRC_MGO  = 11;
constexpr uint32_t S_SRC_RX   = 12;
constexpr uint32_t S_SRC_W0   = 16;  // 16..23 (8 slots)
constexpr uint32_t S_W_RDY0   = 24;  // 24..31 (8 bands)
constexpr uint32_t S_RX0      = 32;  // 32..33 (West & East RMSNorm stat flags)
constexpr uint32_t S_RTOK0    = 40;  // NoC-0 left-to-right row token
constexpr uint32_t S_HTOK0    = 41;  // NoC-0 H-half token
constexpr uint32_t S_SRC_RX0  = 42;
constexpr uint32_t S_RMS_S    = 43;
constexpr uint32_t S_RMS_O    = 44;
constexpr uint32_t S_ATT_GO   = 45;
constexpr uint32_t S_ATT_PTR  = 46;
constexpr uint32_t S_ATT_K    = 47;
constexpr uint32_t S_RBAR_ARR = 48;
constexpr uint32_t S_RBAR_GO  = 49;
constexpr uint32_t S_SRC_RBAR = 50;
constexpr uint32_t S_WORDS    = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;

// Contiguous per-(layer, col) bias table C_BVEC: 44 vectors = 2,816 B per row!
constexpr uint32_t BV_ROW_BYTES = 44 * 64;   // 2,816 B (<= 4,096 B L1_BV_STAGE!)
constexpr uint32_t BV_OFF_QKV   = 0 * 64;    // up to 15 vectors
constexpr uint32_t BV_OFF_O     = 15 * 64;   // up to 4 vectors
constexpr uint32_t BV_OFF_GU    = 19 * 64;   // up to 20 vectors [up, gate] interleaved
constexpr uint32_t BV_OFF_DOWN  = 39 * 64;   // up to 4 vectors
constexpr uint32_t BV_OFF_PE    = 0 * 64;    // extra row (V_L * NCOL + x): [0..3]
constexpr uint32_t BV_OFF_M0    = 4 * 64;    // extra row: [4..19]
constexpr uint32_t BV_OFF_M2    = 20 * 64;   // extra row: [20..27]

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_EPS_V     = 0;
constexpr uint32_t CT_INV_VD    = 1;
constexpr uint32_t CT_OFF_O     = 2;
constexpr uint32_t CT_OFF_GU    = 3;
constexpr uint32_t CT_OFF_DOWN0 = 4;
constexpr uint32_t CT_OFF_DOWN1 = 5;
constexpr uint32_t CT_OFF_M2    = 6;
constexpr uint32_t CT_B0        = 7;   // 7..10: west DRAM bank IDs
constexpr uint32_t CT_B4        = 11;  // 11..14: east DRAM bank IDs
constexpr uint32_t CT_ACC_TILE  = 15;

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
constexpr uint32_t R_N       = 24;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_PIX      = 0;
constexpr uint32_t C_QKV      = 1;
constexpr uint32_t C_CTX      = 2;
constexpr uint32_t C_LNQ_OUT  = 3;
constexpr uint32_t C_MERG_IN  = 4;
constexpr uint32_t C_MERG_H   = 5;
constexpr uint32_t C_M2_TILE  = 6;
constexpr uint32_t C_IMG_OUT  = 7;
constexpr uint32_t C_ROPE     = 8;
constexpr uint32_t C_GAM      = 9;
constexpr uint32_t C_BVEC     = 10;
constexpr uint32_t C_CONST    = 11;
constexpr uint32_t C_WPATCH   = 12;
constexpr uint32_t C_WMERG    = 13;
constexpr uint32_t C_WV0      = 14;  // 14..45: 32 per-block 8-bank bfp8 arenas
constexpr uint32_t C_NOCX0    = 46;  // 46..46+NCOL-1
constexpr uint32_t C_N        = 46 + NCOL;

constexpr FORCE_INLINE uint32_t att_q0_cam(uint32_t grp) { return (grp == 0) ? 0u : ((grp == 1) ? 10u : 20u); }
constexpr FORCE_INLINE uint32_t att_nqr(uint32_t grp) { return (grp == 2) ? 12u : 10u; }

FORCE_INLINE MmSpec mm_spec(
    uint32_t which, uint32_t x, uint32_t off_o, uint32_t off_gu, uint32_t off_dn0, uint32_t off_dn1, uint32_t off_m2) {
    MmSpec s{};
    s.sub = 1;
    switch (which) {
        case MM_PATCH:
            s.ng = V_D; s.kt = V_KP; s.piece = 19; s.ct = 1; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 2; s.arena_off = 0; s.dst_off = L1_W_PATCH; s.w_bf16 = true;
            break;
        case MM_QKV:
            s.ng = 3 * V_HEADS; s.sub = V_HD; s.kt = V_D; s.piece = 40; s.ct = 1; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 2; s.arena_off = 0; s.dst_off = L1_W_QKV; s.w_bf16 = false;
            break;
        case MM_O:
            s.ng = V_D; s.kt = V_DCTX; s.piece = 48; s.ct = 1; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 4; s.arena_off = off_o; s.dst_off = L1_W_O; s.w_bf16 = false;
            break;
        case MM_GU:
            s.ng = V_I; s.kt = V_D; s.piece = 40; s.ct = 2; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 2; s.arena_off = off_gu; s.dst_off = L1_W_GU; s.w_bf16 = false;
            break;
        case MM_DOWN0:
            s.ng = V_D; s.kt = V_DN_K0; s.piece = V_DN_K0; s.ct = 1; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 4; s.arena_off = off_dn0; s.dst_off = L1_W_DOWN0; s.w_bf16 = false;
            break;
        case MM_DOWN1:
            s.ng = V_D; s.kt = V_DN_K1; s.piece = V_DN_K1; s.ct = 1; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 4; s.arena_off = off_dn1; s.dst_off = L1_W_DOWN1; s.w_bf16 = false;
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
    s.pb = s.ct * s.piece * (s.w_bf16 ? w05::T16 : w05::T8);
    s.slot0 = col_slot0(s.ng, s.sub * s.nq, x);
    return s;
}

}  // namespace wv
