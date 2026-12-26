// SPDX-License-Identifier: Apache-2.0
//
// Stage 1 (EO1_VISION) persistent megakernel:
//   - Folded PatchEmbed (608 -> 1280, exact uint8->bf16!)
//   - 32L Qwen2.5-VL-3B ViT (2 cameras x 16 row tiles = 32 row tiles = 8 bands x 4 rows/band;
//     H=1280, 16 heads, HD=80->96 A|B|C 2D RoPE, 28 window-attn blocks + 4 per-camera 2-chunk full-attn
//     blocks {7,15,23,31}, SwiGLU 3420->3520 = 11*10 tiles, 1-acquire ct=2 rp=4 GU!)
//   - 2x2 Merger (ln_q -> [8, 160] -> mlp.0 5120->5120 exact erf GELU -> mlp.2 5120->2048 -> RM rows 0..255
//     inside C_IMG_OUT [257, 2048] where row 256 holds state_proj!)
//   - Dynamic multi-resolution support (ANY camera resolution <= image_max_pixels=100352 via boot-loaded
//     C_ROPE, C_MASK, C_FMASK, C_ATT_META -> ZERO recompile & ZERO trace recapture!)
#pragma once
#include <cstdint>
#include "eo1_common.hpp"

#ifndef EO1_NCOL
#define EO1_NCOL 11
#endif
#ifndef EO1_EAST_X
#define EO1_EAST_X 5
#endif

namespace ev {

constexpr uint32_t NCOL = EO1_NCOL;
constexpr uint32_t EAST_X = EO1_EAST_X;
static_assert(NCOL == 11 || NCOL == 12, "EO1_VISION runs on 11x10 or 12x10");
static_assert(EAST_X >= 1 && EAST_X < NCOL, "Invalid EAST_X");
constexpr uint32_t GRID_Y = 10;
constexpr uint32_t NCORES = NCOL * GRID_Y;
constexpr uint32_t WF_Y = 9;
constexpr uint32_t HUB_X = NCOL - 1;
constexpr uint32_t HUB_Y = 9;

// ------------------------------------------------------------------ Qwen2.5-VL-3B ViT constants (tiles)
constexpr uint32_t V_M_CAM = 16;     // 512 patches/cam (covers ALL resolutions <= 100352 px!)
constexpr uint32_t V_M = 32;         // 2 cameras x 16 = 32 row tiles = 8 bands x 4 rows/band
constexpr uint32_t V_NB = 8;
constexpr uint32_t V_RPB = 4;
constexpr uint32_t V_KP = 19;        // 588 padded to 608
constexpr uint32_t V_D = 40;         // 1280 / 32
constexpr uint32_t V_HEADS = 16;
constexpr uint32_t V_HD = 3;         // 80 padded to 96
constexpr uint32_t V_DCTX = 48;      // 16 * 3
constexpr uint32_t V_NQKV = 144;     // 48 head units * 3
constexpr uint32_t V_I = 110;        // 3420 padded to 3520 (= 11 * 10 exact!)
constexpr uint32_t V_L = 32;         // 32 ViT blocks
constexpr uint32_t FULL_MASK = (1u << 7) | (1u << 15) | (1u << 23) | (1u << 31);

// Merger constants (256 rows = 8 row tiles = 4 bands x 2 rows/band)
constexpr uint32_t M_M = 8;
constexpr uint32_t M_NB = 4;
constexpr uint32_t M_RPB = 2;
constexpr uint32_t M_D = 160;        // 5120 / 32 (40 quads of ct=4)
constexpr uint32_t M_OUT = 64;       // 2048 / 32 (16 quads of ct=4)

// Attention geometry: 64 cores = 16 heads x 4 query-row groups of 8 query tiles each (2 groups/camera!)
constexpr uint32_t ATT_G = 4;
constexpr uint32_t ATT_QR = 8;       // 32 / 4 = 8 query tiles/core (strictly within 1 camera!)
constexpr uint32_t ATT_NCORES = V_HEADS * ATT_G;  // 64 <= 88
constexpr uint32_t FULL_CH = 2;      // 16 / 8 = 2 chunks of 8 key tiles per camera!
constexpr uint32_t FULL_KC = 8;
constexpr uint32_t KSPAN_MAX = 5;
constexpr uint32_t WIN_MSK_CAP = 40; // <= 8 * 5 = 40 window mask tiles
constexpr uint32_t FMASK_BASE = 40;  // 40..55 = 16 full-attn key mask tiles for this camera!
constexpr uint32_t MSK_TOTAL = 56;   // 56 bf16 tiles = 112 KiB static CB_MSK
constexpr uint32_t W_DEPTH = 8;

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
constexpr uint32_t MM_PATCH = 0;  // K=19 (pc=19, nq=1), N=40 (ct=1), bf16 w & in0, rpb=4, NB=8
constexpr uint32_t MM_QKV   = 1;  // K=40 (pc=40, nq=1), N=48*3 (sub=3, ct=1), bfp8 w, bf16 in0
constexpr uint32_t MM_O     = 2;  // K=48 (pc=48, nq=1), N=40 (ct=1), bfp8 w, bf16 in0
constexpr uint32_t MM_GU    = 3;  // K=40 (pc=40, nq=1), N=110 (ct=2 [up,gate], rp=4 -> 8 DST 1 acquire!), bfp8 w, bf16 in0
constexpr uint32_t MM_DOWN0 = 4;  // K=55 (half 0 of 110, pc=55, nq=1), N=40 (ct=1), bfp8 w, bf16 in0
constexpr uint32_t MM_DOWN1 = 5;  // K=55 (half 1 of 110, pc=55, nq=1), N=40 (ct=1), bfp8 w, bf16 in0
constexpr uint32_t MM_M0    = 6;  // K=160 (pc=16, nq=10), N=160 (40 quads, ct=4), bfp8 w, bf16 in0, rpb=2, NB=4
constexpr uint32_t MM_M2    = 7;  // K=160 (pc=16, nq=10), N=64 (16 quads, ct=4), bfp8 w, bf16 in0, rpb=2, NB=4

struct MmSpec {
    uint32_t ng, p0, np, sub, kt, piece, nq, ct, rpb, nb;
    uint32_t w_slots, pb, slot0, arena_off, dst_off;
    uint32_t stride_q, off_q;
    bool w_bf16;
};

// ------------------------------------------------------------------ Circular buffers (0..27, strict 1P/1C!)
constexpr uint32_t CB_IN0   = 0;
constexpr uint32_t CB_IN08  = 1;
constexpr uint32_t CB_W8    = 2;
constexpr uint32_t CB_W16   = 3;
constexpr uint32_t CB_BIAS  = 4;
constexpr uint32_t CB_O16   = 5;
constexpr uint32_t CB_O8    = 6;
constexpr uint32_t CB_STAT  = 7;
constexpr uint32_t CB_R     = 8;
constexpr uint32_t CB_SCR   = 9;
constexpr uint32_t CB_QKV_R = 10;
constexpr uint32_t CB_G_TMP = 11;
constexpr uint32_t CB_Q8    = 12;
constexpr uint32_t CB_KV8   = 13;
constexpr uint32_t CB_MSK   = 14;  // static permanent 56 bf16 tiles (40 window + 16 full-attn mask!)
constexpr uint32_t CB_SS    = 15;
constexpr uint32_t CB_M     = 16;
constexpr uint32_t CB_PL    = 17;
constexpr uint32_t CB_OP    = 18;
constexpr uint32_t CB_OACC  = 19;
// Static permanent CBs (20..27):
constexpr uint32_t CB_CONST = 20;  // bf16 4 tiles: [ONES, IDENT, ZERO, ROPE_P]
constexpr uint32_t CB_SYNC  = 21;  // raw 1024 B
constexpr uint32_t CB_XRES  = 22;  // fp32 16 tiles (64 KiB, UnpackToDestFp32): 4 cols x 4 rows!
constexpr uint32_t CB_ROPE  = 23;  // bf16 20 tiles (40 KiB): 4 rows x 5 RoPE tiles!
constexpr uint32_t CB_GAM   = 24;  // raw 16,640 B: 65 norms x 4 cols x 64 B
constexpr uint32_t CB_HOWN  = 25;  // bfp8 40 tiles (43.5 KiB): 4 rows x 10 cols!
constexpr uint32_t CB_META  = 26;  // raw 64 B: dynamic per-group [wk0, wk1, qsp[0..7]] (NCRISC -> TRISC!)
constexpr uint32_t CB_ARENA = 27;  // raw 921,600 B (900 KiB)
constexpr uint32_t N_CBS    = 28;

// ------------------------------------------------------------------ L1 Arena Offsets (within 921,600 B)
constexpr uint32_t ARENA_BYTES      = 921600;
constexpr uint32_t FEED_SLOT_STRIDE = 88064;   // >= 80 * 1088 = 87,040 B (8 slots = 704,512 B <= 921,600 B)

constexpr uint32_t L1_IN0        = 0;
constexpr uint32_t L1_W_PATCH    = 159744;  // 2 * 19 * 2048 = 77,824 B  (159,744..237,568)
constexpr uint32_t L1_W_QKV      = 331776;  // 6 * 40 * 1088 = 261,120 B (331,776..592,896, bf16 XN=327,680!)
constexpr uint32_t L1_W_O        = 397312;  // 4 * 48 * 1088 = 208,896 B (397,312..606,208, bf16 CTX=393,216!)
constexpr uint32_t L1_W_GU       = 331776;  // 6 * 80 * 1088 = 522,240 B (331,776..854,016, bf16 XN=327,680!)
constexpr uint32_t L1_W_DOWN     = 483328;  // 4 * 55 * 1088 = 239,360 B (483,328..722,688, bf16 H_half=450,560!)
constexpr uint32_t L1_W_MERG     = 659456;  // 3 * 64 * 1088 = 208,896 B (659,456..868,352)

// Fused RMSNorm scratch (L1_RMS_STAT strictly above W_PATCH, W_O, W_DOWN; L1_RMS_R strictly above bf16 XN=327,680!)
constexpr uint32_t L1_RMS_R      = 331776;  // 4 * 12 * 4096 = 196,608 B (331,776..528,384)
constexpr uint32_t L1_RMS_STAT   = 724992;  // 4 * 4096 = 16,384 B (724,992..741,376)
constexpr uint32_t L1_RMS_SCR    = 741376;  // 4 * 4096 = 16,384 B (741,376..757,760)
constexpr uint32_t L1_RMS_O16    = 757760;  // 16 * 2048 = 32,768 B (757,760..790,528)

// QKV / Merger aux scratch (strictly above L1_W_QKV end = 592,896!)
constexpr uint32_t L1_QKV_RAW    = 593920;  // 12 * 2048 = 24,576 B (593,920..618,496)
constexpr uint32_t L1_QKV_O16    = 618496;  // 24 * 2048 = 49,152 B (618,496..667,648)
constexpr uint32_t L1_G_TMP      = 667648;  // 4 * 2048  = 8,192 B  (667,648..675,840)
constexpr uint32_t L1_MERG_O16   = 868352;  // 16 * 2048 = 32,768 B (868,352..901,120)

// Permanently zeroed 8-tile L1_BIAS & 4 KiB staging strictly above ALL W rings!
constexpr uint32_t L1_BIAS       = 901120;  // 8 * 2048 = 16,384 B (901,120..917,504)
constexpr uint32_t L1_BV_STAGE   = 917504;  // 4,096 B (917,504..921,600 -> EXACT 900 KiB!)

// Attention scratch inside CB_ARENA (0..901,120 is 100% free during W_ATTN — 100% bf16 Q/K/V/O!)
constexpr uint32_t L1_ATT_Q8     = 0;       // 24 * 2048 = 49,152 B
constexpr uint32_t L1_ATT_KV8    = 49152;   // 96 * 2048 = 196,608 B (49,152..245,760)
constexpr uint32_t L1_ATT_SS     = 245760;  // 32 * 2048 = 65,536 B  (245,760..311,296)
constexpr uint32_t L1_ATT_M      = 311296;  // 16 * 2048 = 32,768 B  (311,296..344,064)
constexpr uint32_t L1_ATT_PL     = 344064;  // 16 * 4096 = 65,536 B  (344,064..409,600)
constexpr uint32_t L1_ATT_OP     = 409600;  // 48 * 2048 = 98,304 B  (409,600..507,904)
constexpr uint32_t L1_ATT_O8     = 507904;  // 24 * 2048 = 49,152 B  (507,904..557,056)
constexpr uint32_t L1_ATT_D      = 557056;  // 4 * 2048  = 8,192 B   (557,056..565,248)
constexpr uint32_t L1_FA_P       = 565248;  // 16 * 2048 = 32,768 B  (565,248..598,016)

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
constexpr uint32_t S_RTOK     = 8;
constexpr uint32_t S_SRC_GO   = 9;
constexpr uint32_t S_SRC_MGO  = 10;
constexpr uint32_t S_SRC_RX   = 11;
constexpr uint32_t S_SRC_W0   = 12;  // 12..19
constexpr uint32_t S_W_RDY0   = 20;  // 20..27
constexpr uint32_t S_RX0      = 28;  // 28..29 (West & East 2-flag RMSNorm!)
constexpr uint32_t S_RTOK0    = 40;
constexpr uint32_t S_SRC_RX0  = 41;
constexpr uint32_t S_RMS_S    = 42;
constexpr uint32_t S_RMS_O    = 43;
constexpr uint32_t S_ATT_GO   = 44;
constexpr uint32_t S_ATT_PTR  = 45;
constexpr uint32_t S_ATT_K    = 46;
constexpr uint32_t S_WORDS    = 64;
constexpr uint32_t SYNC_BYTES = S_WORDS * STRIDE;
constexpr uint32_t META_BYTES = 64;

// Compact bias table C_BVEC: 32 * 444 + 40 + 160 + 64 = 14,472 vectors of 64B!
constexpr uint32_t BV_QKV   = 0;
constexpr uint32_t BV_O     = 144;
constexpr uint32_t BV_GATE  = 184;
constexpr uint32_t BV_UP    = 294;
constexpr uint32_t BV_DOWN  = 404;
constexpr uint32_t BV_BLK   = 444;
constexpr uint32_t BV_PE    = 32 * BV_BLK;    // 14,208
constexpr uint32_t BV_M0    = BV_PE + V_D;    // 14,248
constexpr uint32_t BV_M2    = BV_M0 + M_D;    // 14,408

// ------------------------------------------------------------------ Compile-time args
constexpr uint32_t CT_EPS_V     = 0;
constexpr uint32_t CT_INV_VD    = 1;
constexpr uint32_t CT_OFF_O     = 2;
constexpr uint32_t CT_OFF_GU    = 3;
constexpr uint32_t CT_OFF_DOWN  = 4;
constexpr uint32_t CT_OFF_M2    = 5;
constexpr uint32_t CT_B0        = 6;   // 6..9: west DRAM bank IDs
constexpr uint32_t CT_B4        = 10;  // 10..13: east DRAM bank IDs
constexpr uint32_t CT_ACC_TILE  = 14;  // TensorAccessorArgs for TILE (+ RM right after)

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
constexpr uint32_t R_NOCY0   = 14;  // 14..23
constexpr uint32_t R_N       = 24;

// ------------------------------------------------------------------ Common runtime args
constexpr uint32_t C_PIX      = 0;   // bf16 TILE [1024, 608]
constexpr uint32_t C_QKV      = 1;   // bfp8 TILE [48*32, 96]
constexpr uint32_t C_CTX      = 2;   // bfp8 TILE [1024, 1536]
constexpr uint32_t C_LNQ_OUT  = 3;   // bf16 TILE [1024, 1280]
constexpr uint32_t C_MERG_IN  = 4;   // bf16 TILE [256, 5120]
constexpr uint32_t C_MERG_H   = 5;   // bf16 TILE [256, 5120]
constexpr uint32_t C_M2_TILE  = 6;   // bf16 TILE [256, 2048]
constexpr uint32_t C_IMG_OUT  = 7;   // bf16 RM   [257, 2048] (Stage 1 writes 0..255; row 256 = state_proj!)
constexpr uint32_t C_ROPE     = 8;   // bf16 TILE [32*5, 32]
constexpr uint32_t C_MASK     = 9;   // bf16 TILE [160, 32]
constexpr uint32_t C_FMASK    = 10;  // bf16 TILE [32, 32]
constexpr uint32_t C_ATT_META = 11;  // uint32 RM [4, 16] (64B pages)
constexpr uint32_t C_GAM      = 12;  // bf16 RM   [65*40, 32]
constexpr uint32_t C_BVEC     = 13;  // bf16 RM   [14472, 32]
constexpr uint32_t C_CONST    = 14;  // bf16 TILE [32, 4*32]
constexpr uint32_t C_WPATCH   = 15;
constexpr uint32_t C_WMERG    = 16;
constexpr uint32_t C_WV0      = 17;  // 17..48: 32 per-block 8-bank bfp8 arenas
constexpr uint32_t C_NOCX0    = 49;  // 49..49+NCOL-1
constexpr uint32_t C_N        = 49 + NCOL;

FORCE_INLINE MmSpec mm_spec(uint32_t which, uint32_t x, uint32_t off_o, uint32_t off_gu, uint32_t off_dn, uint32_t off_m2) {
    MmSpec s{};
    s.sub = 1;
    s.stride_q = 1;
    s.off_q = 0;
    uint32_t slot_nq = 0;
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
        case MM_DOWN0:
        case MM_DOWN1:
            s.ng = V_D; s.kt = 55; s.piece = 55; s.ct = 1; s.rpb = V_RPB; s.nb = V_NB;
            s.w_slots = 4; s.arena_off = off_dn; s.dst_off = L1_W_DOWN; s.w_bf16 = false;
            s.stride_q = 2; s.off_q = (which == MM_DOWN1) ? 1u : 0u;
            slot_nq = 2;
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
    s.pb = s.ct * s.piece * (s.w_bf16 ? eo1::T16 : eo1::T8);
    s.slot0 = col_slot0(s.ng, slot_nq ? slot_nq : (s.sub * s.nq), x);
    return s;
}

}  // namespace ev
