# SPDX-License-Identifier: Apache-2.0
"""Stages 2 & 3 (``LW_CLEAN_PREFILL`` & ``LW_VIDEO_IMAGINE``) host driver sharing ONE swizzled 4.61 GB Video DiT arena."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from ..preprocess import (
    build_clean_causal_mask_tiles,
    build_context_cross_mask_tiles,
    build_future_causal_mask_tiles,
    build_video_3d_rope_tables,
)
from ..weights import LongWAMFoldedWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
LV_VID_KERNELS = {r: str(KDIR / f"lv_vid_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match lv_vid_defs.hpp
OP_DONE, OP_COPY_CTX, OP_MM, OP_NORM, OP_ATTN, OP_CAST_16_32, OP_CAST_32_16, OP_COPY_32 = range(8)
(
    MF_LARGEK, MF_WBF16, MF_GELU, MF_RES_ADD, MF_RES_GATE,
    MF_HAS_BIAS, MF_OUT_FP32, MF_EULER, MF_STEPMOD_GATE, MF_SINGLE, MF_LAST_BFP8, MF_OUT_BFP8, MF_IN0_BFP8,
) = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
NF_RMS, NF_ROPE, NF_IN_FP32, NF_AFFINE, NF_STEPMOD, NF_ROPE_FUT, NF_OUT_BFP8 = 1, 2, 4, 8, 16, 32, 64

(
    B_CTOK, B_TEXT, B_STATE, B_FNOISE, B_XT, B_XT16, B_CTX, B_VCTX, B_ACTX,
    B_XV, B_XNV, B_QV, B_KTMP, B_CTXV, B_HV, B_TBUF,
    B_KV_ALL, B_VV_ALL, B_KVC_ALL, B_VVC_ALL, B_KAC_ALL, B_VAC_ALL,
) = range(22)

CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_PART, CB_O16, CB_O8, CB_O32 = 0, 1, 2, 3, 4, 5, 6, 7, 8
CB_X32, CB_X16, CB_STAT, CB_MR = 9, 10, 11, 12
CB_Q, CB_K, CB_V, CB_SC, CB_M, CB_MF, CB_PF, CB_MSK, CB_IN08 = 13, 14, 15, 16, 17, 18, 19, 20, 21
CB_CONST, CB_OPD, CB_SYNC, CB_OPTAB, CB_ARENA, CB_R16 = 22, 23, 24, 25, 26, 27

PIECE = 16
T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 15 * 69_632  # 1,044,480 B (1020 KB)
OPTAB_BYTES = 560 * 128    # 71,680 B
OPD_BYTES = 128
SYNC_BYTES = 2048
MOD_STEP_STRIDE = C.V_LAYERS * 6 + 2  # 182
CTRL_WORDS = 32


def pack_pair_striped_regions(
    specs: Sequence[Tuple[Any, ...]],
    *,
    dtype=torch.bfloat16,
    tile_bytes: int = T8,
) -> Tuple[torch.Tensor, List[int]]:
    """Pack ``(w_kn, piece, q_outer[, col_w])`` matrices into swizzled 8-bank striped ``[8, T_per_bank, 32, 32]``.

    Swizzled bank bijection: ``slot = g // 8``, ``bank = (g + slot) % 8`` -> eliminates 2-bank stampedes!
    """
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    offsets: List[int] = []
    cur_tiles = 0

    for spec in specs:
        w_kn, piece, q_outer = spec[0], spec[1], spec[2]
        col_w = spec[3] if len(spec) > 3 else 2
        offsets.append(cur_tiles * tile_bytes)
        wt = w_tiles(w_kn.to(dtype))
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
        p_grid = pages.reshape(slots, N_DRAM_BANKS, pt, TILE, TILE)
        s_idx = torch.arange(slots)[:, None]
        b_idx = torch.arange(N_DRAM_BANKS)[None, :]
        src_orig = (b_idx - s_idx) % N_DRAM_BANKS
        swizzled = p_grid[s_idx, src_orig]
        striped = swizzled.permute(1, 0, 2, 3, 4).reshape(N_DRAM_BANKS, slots * pt, TILE, TILE)
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(striped[b])
        cur_tiles += slots * pt

    arena = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
    return arena, offsets


class LongWAMVideoWeightsOnDevice:
    """Shared Stages 2 & 3 swizzled 8-bank bfp8/bf16 arenas, Clean Prefill op table, Imagine mod table & bfp8 KV caches."""

    def __init__(
        self,
        device,
        weights: LongWAMFoldedWeights,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        self.weights = weights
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
            src_r0: int = 0, aux0: int = 0, aux1: int = 0, aux2: int = 0,
        ) -> None:
            ops.append((
                kind, flags, m_t, k_t, n_t,
                src_buf, dst0_buf, dst1_buf, dst2_buf,
                dst0_r0, dst1_r0, dst2_r0, split_nt,
                w_arena_id, w_off, vec0_off, vec1_off,
                src_r0, aux0, aux1, aux2,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ))

        # ---- Arena 30: Misc bf16 (proprio, text_emb x4, v_patch_w, v_proj_out_w) ----
        misc_specs = [
            (weights.proprio_w, 1, False),
            (weights.v_text0_w, PIECE, False),
            (weights.v_text2_w, PIECE, False),
            (weights.a_text0_w, PIECE, False),
            (weights.a_text2_w, PIECE, False),
            (weights.v_patch_w, C.V_PT, False),
            (weights.v_proj_out_w, PIECE, False),
        ]
        misc_arena, misc_offs = pack_pair_striped_regions(misc_specs, dtype=torch.bfloat16, tile_bytes=T16)
        self.w_misc = registry.register("lvv/w_misc", upload_bank_striped_arena(device, misc_arena, dtype=ttnn.bfloat16))
        del misc_arena
        self.wpatch_off = misc_offs[5]
        self.wpout_off = misc_offs[6]

        b_prop = add_vec(weights.proprio_b)
        b_vt0 = add_vec(weights.v_text0_b)
        b_vt2 = add_vec(weights.v_text2_b)
        b_at0 = add_vec(weights.a_text0_b)
        b_at2 = add_vec(weights.a_text2_b)
        self.bpatch_off = add_vec(weights.v_patch_b)
        self.bpout_off = add_vec(weights.v_proj_out_b)

        # ---- Arena 31: 30 Video layers' Cross-Attn K|V (bfp8) ----
        vckv_specs = []
        vckv_b_offs = []
        vckv_nk_offs = []
        for lay in weights.video_layers:
            vckv_specs.append((torch.cat([lay.ca_k_w, lay.ca_v_w], dim=1), PIECE, False))
            vckv_b_offs.append(add_vec(torch.cat([lay.ca_k_b, lay.ca_v_b], dim=0)))
            vckv_nk_offs.append(add_vec(lay.ca_norm_k_w))
        vckv_arena, vckv_offs = pack_pair_striped_regions(vckv_specs, dtype=torch.bfloat16, tile_bytes=T8)
        self.w_vckv = registry.register("lvv/w_vckv", upload_bank_striped_arena(device, vckv_arena, dtype=ttnn.bfloat8_b))
        del vckv_arena, vckv_specs

        # ---- Arena 32: 30 Action layers' Cross-Attn K|V (bfp8) ----
        ackv_specs = []
        ackv_b_offs = []
        ackv_nk_offs = []
        for alay in weights.action_layers:
            ackv_specs.append((torch.cat([alay.ca_k_w, alay.ca_v_w], dim=1), PIECE, False))
            ackv_b_offs.append(add_vec(torch.cat([alay.ca_k_b, alay.ca_v_b], dim=0)))
            ackv_nk_offs.append(add_vec(alay.ca_norm_k_w))
        ackv_arena, ackv_offs = pack_pair_striped_regions(ackv_specs, dtype=torch.bfloat16, tile_bytes=T8)
        self.w_ackv = registry.register("lvv/w_ackv", upload_bank_striped_arena(device, ackv_arena, dtype=ttnn.bfloat8_b))
        del ackv_arena, ackv_specs

        # ---- Uniform per-layer VEC block ----
        self.vbase_img = cur_vec
        clean_mod_offs: List[Tuple[int, ...]] = []
        for l, lay in enumerate(weights.video_layers):
            b0 = cur_vec
            add_vec(torch.cat([lay.sa_q_b, lay.sa_k_b, lay.sa_v_b], dim=0))  # 0..287
            add_vec(lay.sa_norm_q_w)  # 288..383
            add_vec(lay.sa_norm_k_w)  # 384..479
            add_vec(lay.sa_o_b)       # 480..575
            add_vec(lay.norm2_w)      # 576..671
            add_vec(lay.norm2_b)      # 672..767
            add_vec(lay.ca_q_b)       # 768..863
            add_vec(lay.ca_norm_q_w)  # 864..959
            add_vec(lay.ca_o_b)       # 960..1055
            add_vec(lay.ffn0_b)       # 1056..1503
            add_vec(lay.ffn2_b)       # 1504..1599
            assert cur_vec - b0 == 1600, cur_vec - b0

        for lay in weights.video_layers:
            clean_mod_offs.append(tuple(add_vec(lay.mod_t0[i]) for i in range(6)))

        # ---- Stage 2 Clean Prefill Op Table ----
        # 1. Context prep
        emit(OP_COPY_CTX, m_t=4, n_t=128, src_buf=B_TEXT, dst0_buf=B_CTX)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS, m_t=1, k_t=1, n_t=128, src_buf=B_STATE, dst0_buf=B_CTX, dst0_r0=4,
             w_arena_id=30, w_off=misc_offs[0], vec0_off=b_prop)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS | MF_GELU, m_t=5, k_t=128, n_t=96, src_buf=B_CTX, dst0_buf=B_TBUF,
             w_arena_id=30, w_off=misc_offs[1], vec0_off=b_vt0)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS, m_t=5, k_t=96, n_t=96, src_buf=B_TBUF, dst0_buf=B_VCTX,
             w_arena_id=30, w_off=misc_offs[2], vec0_off=b_vt2)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS | MF_GELU, m_t=5, k_t=128, n_t=32, src_buf=B_CTX, dst0_buf=B_TBUF,
             w_arena_id=30, w_off=misc_offs[3], vec0_off=b_at0)
        emit(OP_MM, MF_WBF16 | MF_HAS_BIAS, m_t=5, k_t=32, n_t=32, src_buf=B_TBUF, dst0_buf=B_ACTX,
             w_arena_id=30, w_off=misc_offs[4], vec0_off=b_at2)

        # 2. Precompute 30L Video Cross-KV (bfp8!) -> B_KVC_ALL, B_VVC_ALL
        for l in range(C.V_LAYERS):
            emit(OP_MM, MF_HAS_BIAS | MF_LAST_BFP8, m_t=5, k_t=96, n_t=192, src_buf=B_VCTX,
                 dst0_buf=B_TBUF, dst1_buf=B_VVC_ALL, dst0_r0=0, dst1_r0=l * 5, split_nt=96,
                 w_arena_id=31, w_off=vckv_offs[l], vec0_off=vckv_b_offs[l])
            emit(OP_NORM, NF_RMS | NF_OUT_BFP8, m_t=5, k_t=96, n_t=96, src_buf=B_TBUF, dst0_buf=B_KVC_ALL,
                 dst0_r0=l * 5, vec0_off=vckv_nk_offs[l], aux0=16, aux1=6)

        # 3. Precompute 30L Action Cross-KV (bfp8!) -> B_KAC_ALL, B_VAC_ALL
        for l in range(C.A_LAYERS):
            emit(OP_MM, MF_HAS_BIAS | MF_LAST_BFP8, m_t=5, k_t=32, n_t=192, src_buf=B_ACTX,
                 dst0_buf=B_TBUF, dst1_buf=B_VAC_ALL, dst0_r0=0, dst1_r0=l * 5, split_nt=96,
                 w_arena_id=32, w_off=ackv_offs[l], vec0_off=ackv_b_offs[l])
            emit(OP_NORM, NF_RMS | NF_OUT_BFP8, m_t=5, k_t=96, n_t=96, src_buf=B_TBUF, dst0_buf=B_KAC_ALL,
                 dst0_r0=l * 5, vec0_off=ackv_nk_offs[l], aux0=16, aux1=6)

        # 4. Copy clean_tokens (bf16 [13, 96]) -> B_XV (bf16 [13, 96], matching PyTorch reference!)
        emit(OP_COPY_CTX, m_t=C.CLEAN_MT, n_t=C.V_DT, src_buf=B_CTOK, dst0_buf=B_XV)

        # ---- Arenas 0..29: 30 Wan2.2-5B Video DiT layers (swizzled bfp8, MF_SINGLE col_w=1 on n_t=96!) ----
        self.w_video = []
        for l, lay in enumerate(weights.video_layers):
            lspecs = [
                (torch.cat([lay.sa_q_w, lay.sa_k_w, lay.sa_v_w], dim=1), PIECE, False, 2),  # 0: SA QKV
                (lay.sa_o_w, PIECE, False, 1),                                              # 1: SA O (MF_SINGLE!)
                (lay.ca_q_w, PIECE, False, 1),                                              # 2: CA Q (MF_SINGLE!)
                (lay.ca_o_w, PIECE, False, 1),                                              # 3: CA O (MF_SINGLE!)
                (lay.ffn0_w, PIECE, False, 2),                                              # 4: FFN0
                (lay.ffn2_w, PIECE, True, 1),                                               # 5: FFN2 (Case B MF_SINGLE!)
            ]
            la, loffs = pack_pair_striped_regions(lspecs, dtype=torch.bfloat16, tile_bytes=T8)
            self.w_video.append(
                registry.register(f"lvv/wv_{l}", upload_bank_striped_arena(device, la, dtype=ttnn.bfloat8_b))
            )
            del la, lspecs

            vb = self.vbase_img + l * 1600
            m0 = clean_mod_offs[l]
            kv_r0 = l * C.TOTAL_VIDEO_KV_MT
            vc_r0 = l * C.CONTEXT_MT

            emit(OP_NORM, NF_AFFINE | NF_OUT_BFP8, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_XV, dst0_buf=B_XNV,
                 vec0_off=m0[0], vec1_off=m0[1], aux0=8, aux1=12)
            emit(OP_MM, MF_IN0_BFP8 | MF_HAS_BIAS | MF_LAST_BFP8, m_t=C.CLEAN_MT, k_t=96, n_t=288, src_buf=B_XNV,
                 dst0_buf=B_QV, dst1_buf=B_KTMP, dst2_buf=B_VV_ALL, dst2_r0=kv_r0, split_nt=96,
                 w_arena_id=l, w_off=loffs[0], vec0_off=vb + 0)
            emit(OP_NORM, NF_RMS | NF_ROPE | NF_OUT_BFP8, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_KTMP, dst0_buf=B_KV_ALL,
                 dst0_r0=kv_r0, vec0_off=vb + 384, aux0=8, aux1=12)

            if l == C.V_LAYERS - 1:
                break

            emit(OP_NORM, NF_RMS | NF_ROPE, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_QV, dst0_buf=B_KTMP,
                 vec0_off=vb + 288, aux0=8, aux1=12)
            emit(OP_ATTN, 0, m_t=C.CLEAN_MT, k_t=C.CLEAN_MT, n_t=96, src_buf=B_KTMP,
                 dst0_buf=B_KV_ALL, dst1_buf=B_VV_ALL, dst2_buf=B_CTXV, dst0_r0=kv_r0, dst1_r0=kv_r0, aux0=1)
            emit(OP_MM, MF_IN0_BFP8 | MF_SINGLE | MF_HAS_BIAS | MF_RES_GATE, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_CTXV, dst0_buf=B_XV,
                 w_arena_id=l, w_off=loffs[1], vec0_off=vb + 480, vec1_off=m0[2])
            emit(OP_NORM, NF_AFFINE | NF_OUT_BFP8, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_XV, dst0_buf=B_XNV,
                 vec0_off=vb + 576, vec1_off=vb + 672, aux0=8, aux1=12)
            emit(OP_MM, MF_IN0_BFP8 | MF_SINGLE | MF_HAS_BIAS, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_XNV, dst0_buf=B_QV,
                 w_arena_id=l, w_off=loffs[2], vec0_off=vb + 768)
            emit(OP_NORM, NF_RMS, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_QV, dst0_buf=B_KTMP,
                 vec0_off=vb + 864, aux0=8, aux1=12)
            emit(OP_ATTN, 0, m_t=C.CLEAN_MT, k_t=C.CONTEXT_MT, n_t=96, src_buf=B_KTMP,
                 dst0_buf=B_KVC_ALL, dst1_buf=B_VVC_ALL, dst2_buf=B_CTXV, dst0_r0=vc_r0, dst1_r0=vc_r0, aux0=0)
            emit(OP_MM, MF_IN0_BFP8 | MF_SINGLE | MF_HAS_BIAS | MF_RES_ADD, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_CTXV, dst0_buf=B_XV,
                 w_arena_id=l, w_off=loffs[3], vec0_off=vb + 960)
            emit(OP_NORM, NF_AFFINE | NF_OUT_BFP8, m_t=C.CLEAN_MT, k_t=96, n_t=96, src_buf=B_XV, dst0_buf=B_XNV,
                 vec0_off=m0[3], vec1_off=m0[4], aux0=8, aux1=12)
            emit(OP_MM, MF_IN0_BFP8 | MF_HAS_BIAS | MF_GELU | MF_OUT_BFP8, m_t=C.CLEAN_MT, k_t=96, n_t=448, src_buf=B_XNV, dst0_buf=B_HV,
                 w_arena_id=l, w_off=loffs[4], vec0_off=vb + 1056)
            emit(OP_MM, MF_LARGEK | MF_SINGLE | MF_HAS_BIAS | MF_RES_GATE, m_t=C.CLEAN_MT, k_t=448, n_t=96, src_buf=B_HV, dst0_buf=B_XV,
                 w_arena_id=l, w_off=loffs[5], vec0_off=vb + 1504, vec1_off=m0[5])

        gc.collect()
        self.n_ops_clean = len(ops)
        assert self.n_ops_clean <= 560, self.n_ops_clean

        self.vec = registry.register(
            "lvv/vec",
            ttnn.from_torch(
                torch.cat(vec_chunks, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram,
            ),
        )
        self.step_mod = registry.register(
            "lvv/step_mod",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([(C.MAX_IMAGINE_STEPS + 1) * MOD_STEP_STRIDE * C.V_DT * TILE, TILE]),
                ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram,
            ),
        )

        cos_c, sin_c, cos_f, sin_f = build_video_3d_rope_tables()
        def pack_rope(cos_t, sin_t, mt):
            ct = cos_t.reshape(mt, TILE, 2, TILE).permute(0, 2, 1, 3).reshape(mt * 2 * TILE, TILE)
            st = sin_t.reshape(mt, TILE, 2, TILE).permute(0, 2, 1, 3).reshape(mt * 2 * TILE, TILE)
            return torch.cat([ct, st], dim=0).to(torch.bfloat16).contiguous()

        self.rope_clean = registry.register(
            "lvv/rope_clean",
            ttnn.from_torch(pack_rope(cos_c, sin_c, C.CLEAN_MT), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        self.rope_fut = registry.register(
            "lvv/rope_fut",
            ttnn.from_torch(pack_rope(cos_f, sin_f, C.FUTURE_MT), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        self.msk_cross = registry.register(
            "lvv/msk_cross",
            ttnn.from_torch(build_context_cross_mask_tiles().reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        self.msk_clean = registry.register(
            "lvv/msk_clean",
            ttnn.from_torch(build_clean_causal_mask_tiles().reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        self.msk_fut = registry.register(
            "lvv/msk_fut",
            ttnn.from_torch(build_future_causal_mask_tiles().reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        optab_t = torch.tensor(ops, dtype=torch.int64).to(torch.uint32).contiguous()
        self.optab = registry.register(
            "lvv/optab",
            ttnn.from_torch(optab_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
        )
        self.ctrl_img = registry.register(
            "lvv/ctrl_img",
            ttnn.from_torch(torch.zeros(1, CTRL_WORDS, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram),
        )
        self.consts = consts if consts is not None else registry.register("lvv/consts", make_shared_constants(device))

        def sc(name: str, shape: List[int], dt):
            return registry.register(
                name, ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, ttnn.TILE_LAYOUT, device, dram)
            )

        self.xt = sc("lvv/xt", [C.FUTURE_MT * TILE, C.V_PATCH_DIM], ttnn.float32)
        self.xt16 = sc("lvv/xt16", [C.FUTURE_MT * TILE, C.V_PATCH_DIM], ttnn.bfloat16)
        self.ctx = sc("lvv/ctx", [C.CONTEXT_MT * TILE, 128 * TILE], ttnn.bfloat16)
        self.v_ctx = sc("lvv/v_ctx", [C.CONTEXT_MT * TILE, 96 * TILE], ttnn.bfloat16)
        self.a_ctx = sc("lvv/a_ctx", [C.CONTEXT_MT * TILE, 32 * TILE], ttnn.bfloat16)
        self.x_v = sc("lvv/x_v", [C.CLEAN_MT * TILE, 96 * TILE], ttnn.bfloat16)
        self.xn_v = sc("lvv/xn_v", [C.CLEAN_MT * TILE, 96 * TILE], ttnn.bfloat8_b)
        self.q_v = sc("lvv/q_v", [C.CLEAN_MT * TILE, 96 * TILE], ttnn.bfloat16)
        self.k_tmp = sc("lvv/k_tmp", [C.CLEAN_MT * TILE, 96 * TILE], ttnn.bfloat16)
        self.ctx_v = sc("lvv/ctx_v", [C.CLEAN_MT * TILE, 96 * TILE], ttnn.bfloat8_b)
        self.h_v = sc("lvv/h_v", [C.CLEAN_MT * TILE, 448 * TILE], ttnn.bfloat8_b)
        self.tbuf = sc("lvv/tbuf", [C.CONTEXT_MT * TILE, 96 * TILE], ttnn.bfloat16)

        # Shared bfp8 KV caches exported across Stage 2 -> Stage 3 -> Stage 4!
        self.k_v_all = sc("lvv/k_v_all", [C.V_LAYERS * C.TOTAL_VIDEO_KV_MT * TILE, 96 * TILE], ttnn.bfloat8_b)
        self.v_v_all = sc("lvv/v_v_all", [C.V_LAYERS * C.TOTAL_VIDEO_KV_MT * TILE, 96 * TILE], ttnn.bfloat8_b)
        self.k_vc_all = sc("lvv/k_vc_all", [C.V_LAYERS * C.CONTEXT_MT * TILE, 96 * TILE], ttnn.bfloat8_b)
        self.v_vc_all = sc("lvv/v_vc_all", [C.V_LAYERS * C.CONTEXT_MT * TILE, 96 * TILE], ttnn.bfloat8_b)
        self.k_ac_all = sc("lvv/k_ac_all", [C.A_LAYERS * C.CONTEXT_MT * TILE, 96 * TILE], ttnn.bfloat8_b)
        self.v_ac_all = sc("lvv/v_ac_all", [C.A_LAYERS * C.CONTEXT_MT * TILE, 96 * TILE], ttnn.bfloat8_b)

        self._img_sched_cache: Dict[Tuple[int, float, float], Tuple[Any, Any]] = {}
        self._loaded_img_sched: Optional[Tuple[int, float, float]] = None
        self.upload_s = time.perf_counter() - t0

    def ensure_imagine_schedule(
        self,
        imagine_steps: int = C.DEFAULT_IMAGINE_STEPS,
        imagine_sigma: float = C.DEFAULT_IMAGINE_SIGMA,
        flow_shift: float = C.DEFAULT_FLOW_SHIFT,
    ) -> None:
        """Upload precomputed Stage 3 AdaLN modulations & CTRL block with ZERO recompile & ZERO trace recapture!"""
        import ttnn

        ns = int(imagine_steps)
        sig = round(float(imagine_sigma), 6)
        sh = round(float(flow_shift), 6)
        if not 0 <= ns <= C.MAX_IMAGINE_STEPS:
            raise ValueError(f"imagine_steps={ns} outside [0, {C.MAX_IMAGINE_STEPS}]")
        key = (ns, sig, sh)
        if self._loaded_img_sched == key:
            return
        if key not in self._img_sched_cache:
            bmod, omod, deltas = self.weights.precompute_video_imagine_mod(ns, sig, sh)
            full = torch.zeros(C.MAX_IMAGINE_STEPS + 1, MOD_STEP_STRIDE, C.V_DT, TILE, TILE, dtype=torch.bfloat16)
            for s in range(ns + 1):
                bm_s = bmod[s].to(torch.bfloat16).reshape(C.V_LAYERS * 6, C.V_DT, 1, TILE).expand(-1, -1, TILE, -1)
                full[s, : C.V_LAYERS * 6] = bm_s
                if s < ns:
                    om_s = omod[s].to(torch.bfloat16).reshape(2, C.V_DT, 1, TILE).expand(-1, -1, TILE, -1)
                    full[s, C.V_LAYERS * 6 : MOD_STEP_STRIDE] = om_s
            ht_mod = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ctrl = torch.zeros(CTRL_WORDS, dtype=torch.int64)
            ctrl[0] = ns
            for s in range(ns):
                ctrl[1 + s] = f32_bits(float(deltas[s].item()))
            ht_ctrl = ttnn.from_torch(
                ctrl.to(torch.uint32).view(torch.int32).reshape(1, CTRL_WORDS).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            self._img_sched_cache[key] = (ht_mod, ht_ctrl)

        ht_mod, ht_ctrl = self._img_sched_cache[key]
        ttnn.copy_host_to_device_tensor(ht_mod, self.step_mod)
        ttnn.copy_host_to_device_tensor(ht_ctrl, self.ctrl_img)
        self._loaded_img_sched = key


class LongWAMVideoStageProgram:
    """Persistent Stage 2 (``is_imagine=False``) or Stage 3 (``is_imagine=True``) ``ttnn.generic_op`` program."""

    def __init__(
        self,
        device,
        shared: LongWAMVideoWeightsOnDevice,
        preset: C.LongWAMCompiledPreset,
        registry: PersistentBufferRegistry,
        *,
        is_imagine: bool,
        corexy: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.is_imagine = bool(is_imagine)
        self.ncol = preset.grid_x
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

        if corexy is not None:
            self.corexy = corexy
        else:
            xy_bytes = torch.zeros(256, dtype=torch.uint8)
            for y in range(10):
                for x in range(self.ncol):
                    lin = y * self.ncol + x
                    nx, ny = self._noc[(x, y)]
                    xy_bytes[lin] = nx
                    xy_bytes[128 + lin] = ny
            self.corexy = registry.register(
                f"lvv/corexy_{int(self.is_imagine)}",
                ttnn.from_torch(
                    xy_bytes.view(torch.uint32).reshape(1, 64).contiguous(),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
            )
        self._desc: Dict[Tuple[int, ...], Any] = {}

    def build_descriptor(self, clean_tokens, text_context, state_norm, future_noise):
        import ttnn

        sh = self.shared
        common = [
            int(clean_tokens.buffer_address()),
            int(text_context.buffer_address()),
            int(state_norm.buffer_address()),
            int(future_noise.buffer_address()),
            int(sh.xt.buffer_address()),
            int(sh.xt16.buffer_address()),
            int(sh.ctx.buffer_address()),
            int(sh.v_ctx.buffer_address()),
            int(sh.a_ctx.buffer_address()),
            int(sh.x_v.buffer_address()),
            int(sh.xn_v.buffer_address()),
            int(sh.q_v.buffer_address()),
            int(sh.k_tmp.buffer_address()),
            int(sh.ctx_v.buffer_address()),
            int(sh.h_v.buffer_address()),
            int(sh.tbuf.buffer_address()),
            int(sh.k_v_all.buffer_address()),
            int(sh.v_v_all.buffer_address()),
            int(sh.k_vc_all.buffer_address()),
            int(sh.v_vc_all.buffer_address()),
            int(sh.k_ac_all.buffer_address()),
            int(sh.v_ac_all.buffer_address()),
            int(sh.vec.buffer_address()),
            int(sh.step_mod.buffer_address()),
            int(sh.rope_clean.buffer_address()),
            int(sh.rope_fut.buffer_address()),
            int(sh.msk_cross.buffer_address()),
            int(sh.msk_clean.buffer_address()),
            int(sh.msk_fut.buffer_address()),
            int(sh.consts.buffer_address()),
            int(sh.optab.buffer_address()),
            int(sh.ctrl_img.buffer_address()),
            int(self.corexy.buffer_address()),
            *[int(a.buffer_address()) for a in sh.w_video],
            int(sh.w_misc.buffer_address()),
            int(sh.w_vckv.buffer_address()),
            int(sh.w_ackv.buffer_address()),
        ]
        assert len(common) == 66, len(common)
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cid in (CB_S32, CB_PART, CB_X32, CB_MR, CB_MF):
            modes[cid] = ttnn.UnpackToDestMode.UnpackToDestFp32

        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_IN0, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_W8, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_W16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_PART, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_O16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_O8, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_O32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_X32, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_X16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_STAT, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_MR, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_K, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_V, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_SC, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_MF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_PF, data_format=ttnn.float32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_MSK, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_IN08, data_format=ttnn.bfloat8_b, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_R16, data_format=ttnn.bfloat16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=ttnn.bfloat16, page_size=ARENA_BYTES),
        ]
        optab_sz = 128 if self.is_imagine else OPTAB_BYTES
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
                total_size=optab_sz, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_OPTAB, data_format=ttnn.uint32, page_size=optab_sz)],
            ),
        ]

        ct = [
            sh.n_ops_clean,
            f32_bits(C.V_EPS),
            f32_bits(1.0 / float(C.V_HIDDEN)),
            sh.vbase_img,
            sh.bpatch_off,
            sh.bpout_off,
            sh.wpatch_off,
            sh.wpout_off,
        ] + list(ttnn.TensorAccessorArgs(sh.x_v).get_compile_time_args())

        gx0, gy0 = self._noc[(0, 0)]
        gx1, gy1 = self._noc[(self.ncol - 1, 9)]
        hubx, huby = self._noc[(self.ncol - 1, 9)]
        nocx = [self._noc[(xx, 0)][0] if xx < self.ncol else 0 for xx in range(12)]
        nocy = [self._noc[(0, yy)][1] for yy in range(10)]
        rt = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            wfx = self._noc[(x, 4)][0]
            wf0y = self._noc[(x, 4)][1]
            wf1y = self._noc[(x, 9)][1]
            colx = self._noc[(x, 0)][0]
            for y in range(10):
                rowx0 = self._noc[(0, y)][0]
                rowx1 = self._noc[(self.ncol - 1, y)][0]
                rowy = self._noc[(x, y)][1]
                rt[x][y] = [
                    x, y, y * self.ncol + x,
                    wfx, wf0y, wf1y,
                    hubx, huby, colx, rowy, min(rowx0, rowx1), max(rowx0, rowx1),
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
            ("LW_NCOL", str(self.ncol)),
            ("LW_IS_IMAGINE", "1" if self.is_imagine else "0"),
            ("LW_MM_FID", str(self.preset.mm_fidelity)),
            ("LW_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=LV_VID_KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LV_VID_KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LV_VID_KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, clean_tokens, text_context, state_norm, future_noise):
        import ttnn

        sh = self.shared
        io = [
            clean_tokens, text_context, state_norm, future_noise,
            sh.xt, sh.xt16, sh.ctx, sh.v_ctx, sh.a_ctx,
            sh.x_v, sh.xn_v, sh.q_v, sh.k_tmp, sh.ctx_v, sh.h_v, sh.tbuf,
            sh.k_v_all, sh.v_v_all, sh.k_vc_all, sh.v_vc_all, sh.k_ac_all, sh.v_ac_all,
            sh.vec, sh.step_mod, sh.rope_clean, sh.rope_fut,
            sh.msk_cross, sh.msk_clean, sh.msk_fut,
            sh.consts, sh.optab, sh.ctrl_img, self.corexy,
            *sh.w_video, sh.w_misc, sh.w_vckv, sh.w_ackv,
        ]
        ttnn.generic_op(io, self.build_descriptor(clean_tokens, text_context, state_norm, future_noise))
        return sh.k_v_all, sh.v_v_all, sh.k_ac_all, sh.v_ac_all
