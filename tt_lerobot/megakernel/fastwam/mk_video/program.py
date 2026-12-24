# SPDX-License-Identifier: Apache-2.0
"""Stage 2 (``FASTWAM_VIDEO_PREFILL``) host driver: Proprio + TextEmb + 30L Action Cross-KV + 30L Video DiT."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import (
    N_DRAM_BANKS,
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from .. import config as C
from ..mk_vae.program import make_shared_constants
from ..preprocess import build_context_cross_mask, build_video_3d_rope_tables, build_video_self_mask
from ..weights import FastWAMFoldedWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
FP_KERNELS = {r: str(KDIR / f"fp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match fp_defs.hpp
OP_DONE, OP_COPY_CTX, OP_MM, OP_NORM, OP_ATTN, OP_INIT_X = 0, 1, 2, 3, 4, 5
MF_LARGEK, MF_WBF16, MF_GELU, MF_RES_ADD, MF_RES_GATE, MF_HAS_BIAS, MF_SINGLE = 1, 2, 4, 8, 16, 32, 128
NF_RMS, NF_ROPE, NF_IN_FP32, NF_AFFINE = 1, 2, 4, 8

(
    B_VTOK, B_TEXT, B_STATE, B_CTX, B_VCTX, B_ACTX, B_XV, B_XNV,
    B_QV, B_KTMP, B_CTXV, B_HV, B_VCK, B_VCV, B_KV_ALL, B_VV_ALL,
    B_KAC_ALL, B_VAC_ALL, B_TBUF,
) = range(19)

CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_PART = 0, 1, 2, 3, 4, 5
CB_O16, CB_O32, CB_X32, CB_X16, CB_STAT, CB_MR = 6, 7, 8, 9, 10, 11
CB_Q, CB_K, CB_V, CB_SC, CB_M, CB_MF, CB_PF, CB_MSK = 12, 13, 14, 15, 16, 17, 18, 19
CB_CONST, CB_OPD, CB_SYNC, CB_OPTAB, CB_ARENA = 20, 21, 22, 23, 24

PIECE = 16
T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 696_320
OPTAB_BYTES = 560 * 128
OPD_BYTES = 128
SYNC_BYTES = 2048


def pack_pair_striped_regions(
    specs: Sequence[Tuple[Any, ...]],
    *,
    dtype=torch.bfloat16,
    tile_bytes: int = T8,
) -> Tuple[torch.Tensor, List[int]]:
    """Pack a sequence of ``(w_kn, piece, q_outer[, col_w])`` matrices into swizzled 8-bank striped ``[8, T_per_bank, 32, 32]``.

    Swizzled bank bijection: ``slot = g // 8``, ``bank = (g + slot) % 8`` -> eliminates 2-bank stampedes when
    multiple columns step by even strides (e.g. ``nq = 6`` or ``np * 6 % 8 == 4``)!
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    offsets: List[int] = []
    cur_tiles = 0

    for spec in specs:
        w_kn, piece, q_outer = spec[0], spec[1], spec[2]
        col_w = spec[3] if len(spec) > 3 else 2
        offsets.append(cur_tiles * tile_bytes)
        wt = w_tiles(w_kn.to(dtype))  # [kt, nt, 32, 32]
        kt, nt = wt.shape[0], wt.shape[1]
        assert nt % col_w == 0 and kt % piece == 0, (kt, nt, piece, col_w)
        n_items = nt // col_w
        nq = kt // piece
        pt = col_w * piece
        n_pages = n_items * nq
        slots = (n_pages + N_DRAM_BANKS - 1) // N_DRAM_BANKS

        wt6 = wt.reshape(nq, piece, n_items, col_w, TILE, TILE)
        if q_outer:
            pages = wt6.permute(0, 2, 1, 3, 4, 5).reshape(n_pages, pt, TILE, TILE)
        else:
            pages = wt6.permute(2, 0, 1, 3, 4, 5).reshape(n_pages, pt, TILE, TILE)

        pad_pages = slots * N_DRAM_BANKS - n_pages
        if pad_pages:
            pages = torch.cat([pages, torch.zeros(pad_pages, pt, TILE, TILE, dtype=dtype)], dim=0)
        # Apply swizzled bank bijection: slot = g // 8, bank = (g + slot) % 8!
        p_grid = pages.reshape(slots, N_DRAM_BANKS, pt, TILE, TILE)
        s_idx = torch.arange(slots)[:, None]
        b_idx = torch.arange(N_DRAM_BANKS)[None, :]
        # We want striped[bank, slot] = p_grid[slot, (bank - slot) % 8] so g=(slot*8 + orig) lands at bank=(orig+slot)%8!
        src_orig = (b_idx - s_idx) % N_DRAM_BANKS  # [slots, 8]
        swizzled = p_grid[s_idx, src_orig]  # [slots, 8(bank), pt, 32, 32]
        striped = swizzled.permute(1, 0, 2, 3, 4).reshape(N_DRAM_BANKS, slots * pt, TILE, TILE)
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(striped[b])
        cur_tiles += slots * pt

    arena = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
    return arena, offsets


class FastWAMVideoWeightsOnDevice:
    """Packed Stage 2 (``FASTWAM_VIDEO_PREFILL``) 8-bank bfp8/bf16 arenas, op table, & persistent KV caches."""

    def __init__(
        self,
        device,
        weights: FastWAMFoldedWeights,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        dram = ttnn.DRAM_MEMORY_CONFIG

        vec_chunks: List[torch.Tensor] = []
        cur_vec = 0

        def add_vec(v: torch.Tensor) -> int:
            nonlocal cur_vec
            off = cur_vec
            tiles = row_bcast_tiles(v.to(torch.bfloat16))
            vec_chunks.append(tiles)
            cur_vec += tiles.shape[0]
            return off

        ops: List[Tuple[int, ...]] = []

        def emit(
            kind: int, flags: int = 0, m_t: int = 0, k_t: int = 0, n_t: int = 0,
            src_buf: int = 0, dst0_buf: int = 0, dst1_buf: int = 0, dst2_buf: int = 0,
            dst0_r0: int = 0, dst1_r0: int = 0, dst2_r0: int = 0, split_nt: int = 0,
            w_arena_id: int = 0, w_off: int = 0, vec0_off: int = 0, vec1_off: int = 0,
            src_r0: int = 0, aux0: int = 0, aux1: int = 0,
        ) -> None:
            ops.append((
                kind, flags, m_t, k_t, n_t,
                src_buf, dst0_buf, dst1_buf, dst2_buf,
                dst0_r0, dst1_r0, dst2_r0, split_nt,
                w_arena_id, w_off, vec0_off, vec1_off,
                src_r0, aux0, aux1, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0,
            ))

        # ---- Arena 30: Misc bf16 (proprio + video.text_embedding + action.text_embedding) ----
        misc_specs = [
            (weights.proprio_w, 1, False),
            (weights.v_text0_w, PIECE, False),
            (weights.v_text2_w, PIECE, False),
            (weights.a_text0_w, PIECE, False),
            (weights.a_text2_w, PIECE, False),
        ]
        misc_arena, misc_offs = pack_pair_striped_regions(misc_specs, dtype=torch.bfloat16, tile_bytes=T16)
        self.w_misc = registry.register("fp/w_misc", upload_bank_striped_arena(device, misc_arena, dtype=ttnn.bfloat16))
        del misc_arena

        b_prop = add_vec(weights.proprio_b)
        b_vt0 = add_vec(weights.v_text0_b)
        b_vt2 = add_vec(weights.v_text2_b)
        b_at0 = add_vec(weights.a_text0_b)
        b_at2 = add_vec(weights.a_text2_b)

        # Op 0: copy text_context [4, 128] -> ctx[0..3]
        emit(OP_COPY_CTX, src_buf=B_TEXT, dst0_buf=B_CTX)
        # Op 1: proprio(state [1, 1t]) -> ctx[4]
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS, m_t=1, k_t=1, n_t=128, src_buf=B_STATE, dst0_buf=B_CTX, dst0_r0=4,
             w_arena_id=30, w_off=misc_offs[0], vec0_off=b_prop)
        # Op 2-3: video text_embedding: ctx [5, 128] -> B_TBUF [5, 96] (GELU) -> B_VCTX [5, 96]
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS | MF_GELU, m_t=5, k_t=128, n_t=96, src_buf=B_CTX, dst0_buf=B_TBUF,
             w_arena_id=30, w_off=misc_offs[1], vec0_off=b_vt0)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS, m_t=5, k_t=96, n_t=96, src_buf=B_TBUF, dst0_buf=B_VCTX,
             w_arena_id=30, w_off=misc_offs[2], vec0_off=b_vt2)
        # Op 4-5: action text_embedding: ctx [5, 128] -> B_TBUF [5, 32] (GELU) -> B_ACTX [5, 32]
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS | MF_GELU, m_t=5, k_t=128, n_t=32, src_buf=B_CTX, dst0_buf=B_TBUF,
             w_arena_id=30, w_off=misc_offs[3], vec0_off=b_at0)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS, m_t=5, k_t=32, n_t=32, src_buf=B_TBUF, dst0_buf=B_ACTX,
             w_arena_id=30, w_off=misc_offs[4], vec0_off=b_at2)

        # ---- Arena 31: 30 Action layers' Cross-Attn K|V (bfp8, ~200 MB) ----
        ackv_specs = []
        ackv_b_offs = []
        ackv_nk_offs = []
        for l, alay in enumerate(weights.action_layers):
            w_kv = torch.cat([alay.ca_k_w, alay.ca_v_w], dim=1)  # [1024, 6144]
            b_kv = torch.cat([alay.ca_k_b, alay.ca_v_b], dim=0)  # [6144]
            ackv_specs.append((w_kv, PIECE, False))
            ackv_b_offs.append(add_vec(b_kv))
            ackv_nk_offs.append(add_vec(alay.ca_norm_k_w))
        ackv_arena, ackv_offs = pack_pair_striped_regions(ackv_specs, dtype=torch.bfloat16, tile_bytes=T8)
        self.w_ackv = registry.register("fp/w_ackv", upload_bank_striped_arena(device, ackv_arena, dtype=ttnn.bfloat8_b))
        del ackv_arena, ackv_specs

        for l in range(C.A_LAYERS):
            # Fused K|V -> B_VCK (temp pre-norm K) and B_VAC_ALL[l*5]
            emit(OP_MM, MF_HAS_BIAS, m_t=5, k_t=32, n_t=192, src_buf=B_ACTX,
                 dst0_buf=B_VCK, dst1_buf=B_VAC_ALL, dst0_r0=0, dst1_r0=l * 5, split_nt=96,
                 w_arena_id=31, w_off=ackv_offs[l], vec0_off=ackv_b_offs[l])
            # WanRMSNorm(3072) on B_VCK -> B_KAC_ALL[l*5] (M=5 -> 16 groups x 6 tiles = 80 cores)
            emit(OP_NORM, NF_RMS, m_t=5, k_t=96, n_t=96, src_buf=B_VCK, dst0_buf=B_KAC_ALL,
                 dst0_r0=l * 5, vec0_off=ackv_nk_offs[l], aux0=16, aux1=6)

        # ---- Convert video_tokens (bf16) -> x_v (fp32) ----
        emit(OP_INIT_X, src_buf=B_VTOK, dst0_buf=B_XV)

        # ---- Arenas 0..29: 30 Wan2.2-5B Video DiT layers (bfp8, ~175 MB/layer, packed & uploaded 1 layer at a time!) ----
        self.w_video = []
        for l, lay in enumerate(weights.video_layers):
            v_s1_msa = add_vec(lay.mod_t0[0])
            v_sh_msa = add_vec(lay.mod_t0[1])

            if l < C.V_LAYERS - 1:
                v_g_msa = add_vec(lay.mod_t0[2])
                v_s1_mlp = add_vec(lay.mod_t0[3])
                v_sh_mlp = add_vec(lay.mod_t0[4])
                v_g_mlp = add_vec(lay.mod_t0[5])

                w_sqkv = torch.cat([lay.sa_q_w, lay.sa_k_w, lay.sa_v_w], dim=1)
                b_sqkv = add_vec(torch.cat([lay.sa_q_b, lay.sa_k_b, lay.sa_v_b], dim=0))
                v_snq = add_vec(lay.sa_norm_q_w)
                v_snk = add_vec(lay.sa_norm_k_w)
                b_so = add_vec(lay.sa_o_b)
                v_n3w = add_vec(lay.norm3_w)
                v_n3b = add_vec(lay.norm3_b)
                b_cq = add_vec(lay.ca_q_b)
                w_ckv = torch.cat([lay.ca_k_w, lay.ca_v_w], dim=1)
                b_ckv = add_vec(torch.cat([lay.ca_k_b, lay.ca_v_b], dim=0))
                v_cnq = add_vec(lay.ca_norm_q_w)
                v_cnk = add_vec(lay.ca_norm_k_w)
                b_co = add_vec(lay.ca_o_b)
                b_f0 = add_vec(lay.ffn0_b)
                b_f2 = add_vec(lay.ffn2_b)

                # Use col_w=1 (MF_SINGLE) on n_t=96 ops (sa_o, ca_q, ca_o, ffn2) to cut 22-col imbalance 37.5% -> 14.6%!
                lspecs = [
                    (w_sqkv, PIECE, False, 2),     # 0: self_attn Q|K|V (288 -> 144 pairs)
                    (lay.sa_o_w, PIECE, False, 1), # 1: self_attn O (96 singles!)
                    (lay.ca_q_w, PIECE, False, 1), # 2: cross_attn Q (96 singles!)
                    (w_ckv, PIECE, False, 2),      # 3: cross_attn K|V (M=5)
                    (lay.ca_o_w, PIECE, False, 1), # 4: cross_attn O (96 singles!)
                    (lay.ffn0_w, PIECE, False, 2), # 5: ffn.0 (448 -> 224 pairs)
                    (lay.ffn2_w, PIECE, True, 1),  # 6: ffn.2 (Case B, 96 singles, DST[0..4] 1-sync!)
                ]
                la, loffs = pack_pair_striped_regions(lspecs, dtype=torch.bfloat16, tile_bytes=T8)
                self.w_video.append(registry.register(f"fp/wv_{l}", upload_bank_striped_arena(device, la, dtype=ttnn.bfloat8_b)))
                del la, lspecs, w_sqkv, w_ckv

                # 1. norm1 + t=0 mod: x_v (fp32) -> xn_v (bf16)
                emit(OP_NORM, NF_IN_FP32 | NF_AFFINE, m_t=4, k_t=96, n_t=96, src_buf=B_XV, dst0_buf=B_XNV,
                     vec0_off=v_s1_msa, vec1_off=v_sh_msa, aux0=24, aux1=4)
                # 2. self_attn Q|K|V -> B_QV, B_KTMP, B_VV_ALL[l*4]
                emit(OP_MM, MF_HAS_BIAS, m_t=4, k_t=96, n_t=288, src_buf=B_XNV,
                     dst0_buf=B_QV, dst1_buf=B_KTMP, dst2_buf=B_VV_ALL, dst2_r0=l * 4, split_nt=96,
                     w_arena_id=l, w_off=loffs[0], vec0_off=b_sqkv)
                # 3. norm_q + 3D RoPE: B_QV -> B_XNV
                emit(OP_NORM, NF_RMS | NF_ROPE, m_t=4, k_t=96, n_t=96, src_buf=B_QV, dst0_buf=B_XNV,
                     vec0_off=v_snq, aux0=24, aux1=4)
                # 4. norm_k + 3D RoPE: B_KTMP -> B_KV_ALL[l*4]
                emit(OP_NORM, NF_RMS | NF_ROPE, m_t=4, k_t=96, n_t=96, src_buf=B_KTMP, dst0_buf=B_KV_ALL,
                     dst0_r0=l * 4, vec0_off=v_snk, aux0=24, aux1=4)
                # 5. self_attn SDPA (24h, KV_MT=4)
                emit(OP_ATTN, 0, m_t=4, k_t=4, n_t=96, src_buf=B_XNV, dst0_buf=B_KV_ALL, dst1_buf=B_VV_ALL,
                     dst2_buf=B_CTXV, dst0_r0=l * 4, dst1_r0=l * 4, aux0=0)
                # 6. self_attn O + gated residual (MF_SINGLE!)
                emit(OP_MM, MF_SINGLE | MF_HAS_BIAS | MF_RES_GATE, m_t=4, k_t=96, n_t=96, src_buf=B_CTXV, dst0_buf=B_XV,
                     w_arena_id=l, w_off=loffs[1], vec0_off=b_so, vec1_off=v_g_msa)
                # 7. norm3 (affine LN): x_v -> xn_v
                emit(OP_NORM, NF_IN_FP32 | NF_AFFINE, m_t=4, k_t=96, n_t=96, src_buf=B_XV, dst0_buf=B_XNV,
                     vec0_off=v_n3w, vec1_off=v_n3b, aux0=24, aux1=4)
                # 8. cross_attn Q: xn_v -> B_QV (MF_SINGLE!)
                emit(OP_MM, MF_SINGLE | MF_HAS_BIAS, m_t=4, k_t=96, n_t=96, src_buf=B_XNV, dst0_buf=B_QV,
                     w_arena_id=l, w_off=loffs[2], vec0_off=b_cq)
                # 9. cross_attn norm_q: B_QV -> B_XNV
                emit(OP_NORM, NF_RMS, m_t=4, k_t=96, n_t=96, src_buf=B_QV, dst0_buf=B_XNV,
                     vec0_off=v_cnq, aux0=24, aux1=4)
                # 10. cross_attn K|V: B_VCTX [5, 96] -> B_TBUF, B_VCV
                emit(OP_MM, MF_HAS_BIAS, m_t=5, k_t=96, n_t=192, src_buf=B_VCTX,
                     dst0_buf=B_TBUF, dst1_buf=B_VCV, split_nt=96,
                     w_arena_id=l, w_off=loffs[3], vec0_off=b_ckv)
                # 11. cross_attn norm_k: B_TBUF -> B_VCK
                emit(OP_NORM, NF_RMS, m_t=5, k_t=96, n_t=96, src_buf=B_TBUF, dst0_buf=B_VCK,
                     vec0_off=v_cnk, aux0=16, aux1=6)
                # 12. cross_attn SDPA (24h, KV_MT=5)
                emit(OP_ATTN, 0, m_t=4, k_t=5, n_t=96, src_buf=B_XNV, dst0_buf=B_VCK, dst1_buf=B_VCV,
                     dst2_buf=B_CTXV, aux0=1)
                # 13. cross_attn O + residual (MF_SINGLE!)
                emit(OP_MM, MF_SINGLE | MF_HAS_BIAS | MF_RES_ADD, m_t=4, k_t=96, n_t=96, src_buf=B_CTXV, dst0_buf=B_XV,
                     w_arena_id=l, w_off=loffs[4], vec0_off=b_co)
                # 14. norm2 + t=0 mod: x_v -> xn_v
                emit(OP_NORM, NF_IN_FP32 | NF_AFFINE, m_t=4, k_t=96, n_t=96, src_buf=B_XV, dst0_buf=B_XNV,
                     vec0_off=v_s1_mlp, vec1_off=v_sh_mlp, aux0=24, aux1=4)
                # 15. ffn.0 + GELU-tanh: xn_v [4, 96] -> B_HV [4, 448]
                emit(OP_MM, MF_HAS_BIAS | MF_GELU, m_t=4, k_t=96, n_t=448, src_buf=B_XNV, dst0_buf=B_HV,
                     w_arena_id=l, w_off=loffs[5], vec0_off=b_f0)
                # 16. ffn.2 (Case B + MF_SINGLE, DST[0..4] 1-sync!) + gated residual: x_v += gate_mlp * out
                emit(OP_MM, MF_LARGEK | MF_SINGLE | MF_HAS_BIAS | MF_RES_GATE, m_t=4, k_t=448, n_t=96, src_buf=B_HV, dst0_buf=B_XV,
                     w_arena_id=l, w_off=loffs[6], vec0_off=b_f2, vec1_off=v_g_mlp)
            else:
                # Layer 29: ONLY norm1 + K|V + norm_k + 3D RoPE!
                w_skv = torch.cat([lay.sa_k_w, lay.sa_v_w], dim=1)
                b_skv = add_vec(torch.cat([lay.sa_k_b, lay.sa_v_b], dim=0))
                v_snk = add_vec(lay.sa_norm_k_w)
                la, loffs = pack_pair_striped_regions([(w_skv, PIECE, False)], dtype=torch.bfloat16, tile_bytes=T8)
                self.w_video.append(registry.register(f"fp/wv_{l}", upload_bank_striped_arena(device, la, dtype=ttnn.bfloat8_b)))
                del la, w_skv

                emit(OP_NORM, NF_IN_FP32 | NF_AFFINE, m_t=4, k_t=96, n_t=96, src_buf=B_XV, dst0_buf=B_XNV,
                     vec0_off=v_s1_msa, vec1_off=v_sh_msa, aux0=24, aux1=4)
                emit(OP_MM, MF_HAS_BIAS, m_t=4, k_t=96, n_t=192, src_buf=B_XNV,
                     dst0_buf=B_KTMP, dst1_buf=B_VV_ALL, dst1_r0=l * 4, split_nt=96,
                     w_arena_id=l, w_off=loffs[0], vec0_off=b_skv)
                emit(OP_NORM, NF_RMS | NF_ROPE, m_t=4, k_t=96, n_t=96, src_buf=B_KTMP, dst0_buf=B_KV_ALL,
                     dst0_r0=l * 4, vec0_off=v_snk, aux0=24, aux1=4)

        gc.collect()
        self.n_ops = len(ops)
        assert self.n_ops <= 560, self.n_ops

        # Upload VEC, 3D RoPE, Attention masks, OpTable, Constants
        self.vec = registry.register(
            "fp/vec",
            ttnn.from_torch(
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        cos_v, sin_v = build_video_3d_rope_tables()  # each [128, 64] = 4x2 tiles
        # Pack as [16 * 32, 32]: tiles 0..7 = cos (row-major 4x2), tiles 8..15 = sin (row-major 4x2)
        cos_t = cos_v.reshape(4, TILE, 2, TILE).permute(0, 2, 1, 3).reshape(8 * TILE, TILE)
        sin_t = sin_v.reshape(4, TILE, 2, TILE).permute(0, 2, 1, 3).reshape(8 * TILE, TILE)
        rope_t = torch.cat([cos_t, sin_t], dim=0).to(torch.bfloat16).contiguous()
        self.rope = registry.register(
            "fp/rope",
            ttnn.from_torch(rope_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        # 2 mask tiles: [0]=self(last tile 3: cols 96..127 -> 0..1 valid, 2..31 masked), [1]=cross(last tile 4: cols 128..159 -> 0 valid, 1..31 masked)
        m_self = build_video_self_mask()[:, 96:128]   # [32, 32]
        m_cross = build_context_cross_mask()[:, 128:160]  # [32, 32]
        self.msk = registry.register(
            "fp/msk",
            ttnn.from_torch(
                torch.cat([m_self, m_cross], dim=0).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        optab_t = torch.tensor(ops, dtype=torch.int64).to(torch.uint32).contiguous()  # [n_ops, 24] uint32 = 96B/page
        self.optab = registry.register(
            "fp/optab",
            ttnn.from_torch(optab_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
        )
        self.consts = consts if consts is not None else registry.register("fp/consts", make_shared_constants(device))

        # Persistent scratch buffers & output KV caches (passed to Stage 3!)
        def sc(name: str, shape: List[int], dt):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, ttnn.TILE_LAYOUT, device, dram),
            )

        self.ctx = sc("fp/ctx", [5 * TILE, 128 * TILE], ttnn.bfloat16)
        self.v_ctx = sc("fp/v_ctx", [5 * TILE, 96 * TILE], ttnn.bfloat16)
        self.a_ctx = sc("fp/a_ctx", [5 * TILE, 32 * TILE], ttnn.bfloat16)
        self.x_v = sc("fp/x_v", [4 * TILE, 96 * TILE], ttnn.float32)
        self.xn_v = sc("fp/xn_v", [4 * TILE, 96 * TILE], ttnn.bfloat16)
        self.q_v = sc("fp/q_v", [4 * TILE, 96 * TILE], ttnn.bfloat16)
        self.k_tmp = sc("fp/k_tmp", [4 * TILE, 96 * TILE], ttnn.bfloat16)
        self.ctx_v = sc("fp/ctx_v", [4 * TILE, 96 * TILE], ttnn.bfloat16)
        self.h_v = sc("fp/h_v", [4 * TILE, 448 * TILE], ttnn.bfloat16)
        self.vc_k = sc("fp/vc_k", [5 * TILE, 96 * TILE], ttnn.bfloat16)
        self.vc_v = sc("fp/vc_v", [5 * TILE, 96 * TILE], ttnn.bfloat16)
        self.tbuf = sc("fp/tbuf", [5 * TILE, 96 * TILE], ttnn.bfloat16)

        # Shared KV caches exported to Stage 3!
        self.k_v_all = sc("fp/k_v_all", [C.V_LAYERS * 4 * TILE, 96 * TILE], ttnn.bfloat16)
        self.v_v_all = sc("fp/v_v_all", [C.V_LAYERS * 4 * TILE, 96 * TILE], ttnn.bfloat16)
        self.k_ac_all = sc("fp/k_ac_all", [C.A_LAYERS * 5 * TILE, 96 * TILE], ttnn.bfloat16)
        self.v_ac_all = sc("fp/v_ac_all", [C.A_LAYERS * 5 * TILE, 96 * TILE], ttnn.bfloat16)

        self.upload_s = time.perf_counter() - t0


class FastWAMVideoPrefillProgram:
    """Persistent Stage 2 ``ttnn.generic_op`` program (Proprio + TextEmb + 30L Action Cross-KV + 30L Video DiT)."""

    def __init__(
        self,
        device,
        shared: FastWAMVideoWeightsOnDevice,
        preset: C.FastWAMCompiledPreset,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

        # 256-byte core_xy table: bytes 0..127 = noc_x[lin], bytes 128..255 = noc_y[lin]
        xy_bytes = torch.zeros(256, dtype=torch.uint8)
        for y in range(10):
            for x in range(self.ncol):
                lin = y * self.ncol + x
                nx, ny = self._noc[(x, y)]
                xy_bytes[lin] = nx
                xy_bytes[128 + lin] = ny
        self.corexy = registry.register(
            "fp/corexy",
            ttnn.from_torch(
                xy_bytes.view(torch.uint32).reshape(1, 64).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
        )
        self._desc: Dict[Tuple[int, ...], Any] = {}

    def build_descriptor(self, video_tokens, text_context, state_norm):
        import ttnn

        sh = self.shared
        common = [
            int(video_tokens.buffer_address()),
            int(text_context.buffer_address()),
            int(state_norm.buffer_address()),
            int(sh.ctx.buffer_address()),
            int(sh.v_ctx.buffer_address()),
            int(sh.a_ctx.buffer_address()),
            int(sh.x_v.buffer_address()),
            int(sh.xn_v.buffer_address()),
            int(sh.q_v.buffer_address()),
            int(sh.k_tmp.buffer_address()),
            int(sh.ctx_v.buffer_address()),
            int(sh.h_v.buffer_address()),
            int(sh.vc_k.buffer_address()),
            int(sh.vc_v.buffer_address()),
            int(sh.k_v_all.buffer_address()),
            int(sh.v_v_all.buffer_address()),
            int(sh.k_ac_all.buffer_address()),
            int(sh.v_ac_all.buffer_address()),
            int(sh.tbuf.buffer_address()),
            int(sh.vec.buffer_address()),
            int(sh.rope.buffer_address()),
            int(sh.msk.buffer_address()),
            int(sh.consts.buffer_address()),
            int(sh.optab.buffer_address()),
            int(self.corexy.buffer_address()),
            *[int(a.buffer_address()) for a in sh.w_video],
            int(sh.w_misc.buffer_address()),
            int(sh.w_ackv.buffer_address()),
        ]
        assert len(common) == 57
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cid in (CB_S32, CB_PART, CB_X32, CB_MR, CB_MF):
            modes[cid] = ttnn.UnpackToDestMode.UnpackToDestFp32

        # Alias ALL dynamic CBs (0..20) + CB_ARENA (24) onto ONE contiguous 640 KB L1 arena!
        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_IN0, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_W8, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_W16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_PART, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_O16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_O32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_X32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_X16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_STAT, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_MR, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_K, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_V, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SC, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_MF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_PF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_MSK, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=ttnn.bfloat16, page_size=ARENA_BYTES),
        ]
        cbs = [
            ttnn.CBDescriptor(total_size=ARENA_BYTES, core_ranges=cores, format_descriptors=arena_fds),
            ttnn.CBDescriptor(
                total_size=4 * T16, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_CONST, data_format=ttnn.bfloat16, page_size=T16)],
            ),
            ttnn.CBDescriptor(
                total_size=4 * OPD_BYTES, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_OPD, data_format=ttnn.uint32, page_size=OPD_BYTES)],
            ),
            ttnn.CBDescriptor(
                total_size=SYNC_BYTES, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_SYNC, data_format=ttnn.uint32, page_size=SYNC_BYTES)],
            ),
            ttnn.CBDescriptor(
                total_size=OPTAB_BYTES, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_OPTAB, data_format=ttnn.uint32, page_size=OPTAB_BYTES)],
            ),
        ]

        ct = [
            sh.n_ops,
            f32_bits(C.V_EPS),
            f32_bits(1.0 / float(C.V_HIDDEN)),
        ] + list(ttnn.TensorAccessorArgs(sh.x_v).get_compile_time_args())

        gx0, gy0 = self._noc[(0, 0)]
        gx1, gy1 = self._noc[(self.ncol - 1, 9)]
        hubx, huby = self._noc[(self.ncol - 1, 9)]
        nocx = [self._noc[(xx, 0)][0] if xx < self.ncol else 0 for xx in range(12)]
        nocy = [self._noc[(0, yy)][1] for yy in range(10)]
        rt = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            wfx, wfy = self._noc[(x, 8)]
            wf0y = self._noc[(x, 4)][1]   # Group 0 feeder at y=4 (noc_y=6  -> NoC-1 -Y -> 5..2)
            wf1y = self._noc[(x, 9)][1]   # Group 1 feeder at y=9 (noc_y=11 -> NoC-1 -Y -> 10..7)
            colx = self._noc[(x, 0)][0]
            for y in range(10):
                ifx, ify = self._noc[(min(y, 4), 9)]
                rowx0 = self._noc[(0, y)][0]
                rowx1 = self._noc[(self.ncol - 1, y)][0]
                rowy = self._noc[(x, y)][1]
                rt[x][y] = [
                    x, y, y * self.ncol + x, wfx, wfy, wf0y, wf1y, ifx, ify, hubx, huby,
                    colx, rowy, min(rowx0, rowx1), max(rowx0, rowx1),
                    min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1),
                    *nocx, *nocy,
                ]

        fid_map = {2: ttnn.MathFidelity.HiFi2, 3: ttnn.MathFidelity.HiFi3, 4: ttnn.MathFidelity.HiFi4}
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid_map[self.preset.mm_fidelity],
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes
        defines = [
            ("FW_NCOL", str(self.ncol)),
            ("FW_MM_FID", str(self.preset.mm_fidelity)),
            ("FW_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=FP_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=FP_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=FP_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, video_tokens, text_context, state_norm):
        import ttnn

        sh = self.shared
        io = [
            video_tokens, text_context, state_norm,
            sh.ctx, sh.v_ctx, sh.a_ctx, sh.x_v, sh.xn_v,
            sh.q_v, sh.k_tmp, sh.ctx_v, sh.h_v, sh.vc_k, sh.vc_v,
            sh.k_v_all, sh.v_v_all, sh.k_ac_all, sh.v_ac_all, sh.tbuf,
            sh.vec, sh.rope, sh.msk, sh.consts, sh.optab, self.corexy,
            *sh.w_video, sh.w_misc, sh.w_ackv,
        ]
        ttnn.generic_op(io, self.build_descriptor(video_tokens, text_context, state_norm))
        return sh.k_v_all, sh.v_v_all, sh.k_ac_all, sh.v_ac_all
