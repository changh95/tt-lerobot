# SPDX-License-Identifier: Apache-2.0
"""Tensor-Parallel weight sharding helpers for Long-WAM Video DiT (30L Wan2.2-5B) & ActionExpert (30L)."""

from __future__ import annotations

from typing import List, Tuple

import torch

from tt_lerobot.megakernel.common import N_DRAM_BANKS, TILE
from tt_lerobot.megakernel.longwam import config as C
from tt_lerobot.megakernel.longwam.mk_video.program import PIECE, T8, pack_pair_striped_regions
from tt_lerobot.megakernel.longwam.weights import (
    ActionLayerWeights,
    LongWAMFoldedWeights,
    VideoLayerWeights,
    w_tiles,
)


def shard_video_layer_bfp8_arena(
    lay: VideoLayerWeights,
    coord: int,
    tp_size: int,
) -> Tuple[torch.Tensor, List[int]]:
    """Pack ONE TP-sharded Wan2.2-5B Video DiT layer into a swizzled 8-bank bfp8 ``[8, T_per_bank, 32, 32]`` arena.

    Sharding (``TP in {2, 4}``):
      - Column-Parallel: ``SA QKV`` (``[3072, 3*H_TP]``), ``CA Q`` (``[3072, H_TP]``), ``FFN0`` (``[3072, F_TP]``)
      - Row-Parallel:    ``SA O`` (``[H_TP, 3072]``), ``CA O`` (``[H_TP, 3072]``), ``FFN2`` (``[F_TP, 3072]``)
    """
    assert tp_size in (2, 4) and 0 <= coord < tp_size
    h_tp = C.V_HIDDEN // tp_size
    f_tp = C.V_FFN // tp_size
    h0, h1 = coord * h_tp, (coord + 1) * h_tp
    f0, f1 = coord * f_tp, (coord + 1) * f_tp
    piece_o = 8 if tp_size == 4 else PIECE

    lspecs = [
        (torch.cat([lay.sa_q_w[:, h0:h1], lay.sa_k_w[:, h0:h1], lay.sa_v_w[:, h0:h1]], dim=1), PIECE, False, 2),
        (lay.sa_o_w[h0:h1, :].contiguous(), piece_o, False, 1),
        (lay.ca_q_w[:, h0:h1].contiguous(), PIECE, False, 1),
        (lay.ca_o_w[h0:h1, :].contiguous(), piece_o, False, 1),
        (lay.ffn0_w[:, f0:f1].contiguous(), PIECE, False, 2),
        (lay.ffn2_w[f0:f1, :].contiguous(), PIECE, True, 1),
    ]
    return pack_pair_striped_regions(lspecs, dtype=torch.bfloat16, tile_bytes=T8)


def pack_action_core_streams_tp(
    weights: LongWAMFoldedWeights,
    coord: int,
    tp_size: int,
    *,
    wp_tiles: int = 8,
) -> Tuple[torch.Tensor, List[int], List[int]]:
    """Pack ONE chip's TP-sharded 30L ActionExpert unified 8-bank bfp8 weight stream arena (``wid 0..95``).

    Exact sharding (``TP in {2, 4}``, ``H_TP = 24/TP``, ``ATT_TP = 96/TP``, ``F_TP = 128/TP``):
      - ``SA QKV``: 72 cores (24/band, ``S_H = 24/H_TP`` sub-cores per head, ``d_per_core = 4/S_H`` tiles/core)
        * ``TP=2``: ``sub=0`` (``wid=band*32 + h``) gets ``d=0..1`` (64t); ``sub=1`` (``wid=band*32 + 12 + h``) gets ``d=2..3`` (64t)
        * ``TP=4``: ``sub=0..3`` (``wid=band*32 + sub*6 + h``) gets ``d=sub`` (32t)
      - ``SA O`` & ``CA O``: 96 cores (3 bands x 32 cols, ``k_slice = ATT_TP // 3`` = 16 for TP=2, 8 for TP=4)
      - ``CA Q``: ``ATT_TP`` cores (48 for TP=2, 24 for TP=4; ``wid = d * H_TP + h`` gets ``[32, 1]`` = 32t)
      - ``FF0``: ``F_TP`` cores (64 for TP=2, 32 for TP=4; 1 col/core = 32t)
      - ``FF2``: 64 cores (2 bands x 32 cols, ``k_slice = F_TP // 2`` = 32 for TP=2, 16 for TP=4)
    Every op uses a multiple of 8 cores -> PERFECT 8-bank balance across all 8 DRAM banks!
    """
    assert tp_size in (2, 4) and 0 <= coord < tp_size
    h_tp = C.A_HEADS // tp_size          # 12 (TP=2) or 6 (TP=4)
    att_tp = C.A_AT // tp_size           # 48 (TP=2) or 24 (TP=4)
    f_tp = C.A_FT // tp_size             # 64 (TP=2) or 32 (TP=4)
    s_h = tp_size                        # sub-cores per head in SA QKV (2 or 4)
    d_pc = 4 // s_h                      # d-tiles per core in SA QKV (2 or 1)
    k_slice_o = att_tp // 3              # 16 (TP=2) or 8 (TP=4)
    k_slice_f = f_tp // 2                # 32 (TP=2) or 16 (TP=4)

    a0, a1 = coord * att_tp * TILE, (coord + 1) * att_tp * TILE
    f0, f1 = coord * f_tp * TILE, (coord + 1) * f_tp * TILE

    wp_bytes = wp_tiles * T8
    core_tiles: List[List[torch.Tensor]] = [[] for _ in range(96)]

    for lay in weights.action_layers:
        wt_q = w_tiles(lay.sa_q_w[:, a0:a1].contiguous())  # [32, att_tp, 32, 32]
        wt_k = w_tiles(lay.sa_k_w[:, a0:a1].contiguous())
        wt_v = w_tiles(lay.sa_v_w[:, a0:a1].contiguous())
        for sub in range(s_h):
            for h in range(h_tp):
                c0 = h * 4 + sub * d_pc
                loc = sub * h_tp + h  # 0..23
                core_tiles[loc].append(wt_q[:, c0 : c0 + d_pc].reshape(32 * d_pc, TILE, TILE))
                core_tiles[32 + loc].append(wt_k[:, c0 : c0 + d_pc].reshape(32 * d_pc, TILE, TILE))
                core_tiles[64 + loc].append(wt_v[:, c0 : c0 + d_pc].reshape(32 * d_pc, TILE, TILE))

        wt_so = w_tiles(lay.sa_o_w[a0:a1, :].contiguous())  # [att_tp, 32, 32, 32]
        for kg in range(3):
            for n in range(32):
                core_tiles[kg * 32 + n].append(wt_so[kg * k_slice_o : (kg + 1) * k_slice_o, n])

        wt_cq = w_tiles(lay.ca_q_w[:, a0:a1].contiguous())  # [32, att_tp, 32, 32]
        for d in range(4):
            for h in range(h_tp):
                core_tiles[d * h_tp + h].append(wt_cq[:, h * 4 + d])

        wt_co = w_tiles(lay.ca_o_w[a0:a1, :].contiguous())
        for kg in range(3):
            for n in range(32):
                core_tiles[kg * 32 + n].append(wt_co[kg * k_slice_o : (kg + 1) * k_slice_o, n])

        wt_f0 = w_tiles(lay.ffn0_w[:, f0:f1].contiguous())  # [32, f_tp, 32, 32]
        for p in range(f_tp):
            core_tiles[p].append(wt_f0[:, p])

        wt_f2 = w_tiles(lay.ffn2_w[f0:f1, :].contiguous())  # [f_tp, 32, 32, 32]
        for kg in range(2):
            for n in range(32):
                core_tiles[kg * 32 + n].append(wt_f2[kg * k_slice_f : (kg + 1) * k_slice_f, n])

    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    bank_cur_pages = [0] * N_DRAM_BANKS
    w_offs = [0] * 96
    w_pages = [0] * 96
    for wid in range(96):
        b = wid % N_DRAM_BANKS
        cat = torch.cat(core_tiles[wid], dim=0).to(torch.bfloat16).contiguous()
        assert cat.shape[0] % wp_tiles == 0, (wid, cat.shape[0], wp_tiles)
        npages = cat.shape[0] // wp_tiles
        w_offs[wid] = bank_cur_pages[b] * wp_bytes
        w_pages[wid] = npages
        bank_chunks[b].append(cat)
        bank_cur_pages[b] += npages
        core_tiles[wid] = []

    assert len(set(bank_cur_pages)) == 1, f"Bank imbalance on coord {coord}: {bank_cur_pages}"
    arena = torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)
    return arena, w_offs, w_pages


def pack_action_compact_vec_tp(
    weights: LongWAMFoldedWeights,
    coord: int,
    tp_size: int,
    *,
    vec_slots: int = 608,
) -> torch.Tensor:
    """Pack compact 1-row ``[96, vec_slots * 32]`` bf16 bias/norm vectors for TP rank ``coord``."""
    assert tp_size in (2, 4) and 0 <= coord < tp_size
    h_tp = C.A_HEADS // tp_size
    att_tp = C.A_AT // tp_size
    f_tp = C.A_FT // tp_size
    s_h = tp_size
    d_pc = 4 // s_h
    a0, a1 = coord * att_tp * TILE, (coord + 1) * att_tp * TILE
    f0, f1 = coord * f_tp * TILE, (coord + 1) * f_tp * TILE

    out = torch.zeros(96, vec_slots, TILE, dtype=torch.bfloat16)
    for l, lay in enumerate(weights.action_layers):
        b0 = l * 20
        sq = lay.sa_q_b[a0:a1].reshape(h_tp, 4, TILE)
        sk = lay.sa_k_b[a0:a1].reshape(h_tp, 4, TILE)
        sv = lay.sa_v_b[a0:a1].reshape(h_tp, 4, TILE)
        nq = lay.sa_norm_q_w[a0:a1].reshape(h_tp, 4, TILE)
        nk = lay.sa_norm_k_w[a0:a1].reshape(h_tp, 4, TILE)
        so = lay.sa_o_b.reshape(32, TILE)
        n2w = lay.norm2_w.reshape(32, TILE)
        n2b = lay.norm2_b.reshape(32, TILE)
        cq = lay.ca_q_b[a0:a1].reshape(h_tp, 4, TILE)
        cnq = lay.ca_norm_q_w[a0:a1].reshape(h_tp, 4, TILE)
        co = lay.ca_o_b.reshape(32, TILE)
        ff0 = lay.ffn0_b[f0:f1].reshape(f_tp, TILE)
        ff2 = lay.ffn2_b.reshape(32, TILE)

        # SA QKV bias on each sub-core (d_pc slots at b0 + 0..d_pc-1); full 4-tile norm_q/norm_k on sub=0 (wid h)!
        for sub in range(s_h):
            for h in range(h_tp):
                loc = sub * h_tp + h
                c0 = sub * d_pc
                out[loc, b0 + 0 : b0 + d_pc] = sq[h, c0 : c0 + d_pc]
                out[32 + loc, b0 + 0 : b0 + d_pc] = sk[h, c0 : c0 + d_pc]
                out[64 + loc, b0 + 0 : b0 + d_pc] = sv[h, c0 : c0 + d_pc]
        for h in range(h_tp):
            out[h, b0 + 4 : b0 + 8] = nq[h]
            out[h, b0 + 12 : b0 + 16] = cnq[h]
            out[32 + h, b0 + 4 : b0 + 8] = nk[h]
        for n in range(32):
            out[n, b0 + 8] = so[n]
            out[n, b0 + 9] = n2w[n]
            out[n, b0 + 10] = n2b[n]
            out[n, b0 + 16] = co[n]
            out[n, b0 + 19] = ff2[n]
        for d in range(4):
            for h in range(h_tp):
                out[d * h_tp + h, b0 + 11] = cq[h, d]
        for p in range(f_tp):
            out[p, b0 + 17] = ff0[p]

    enc_b = weights.a_enc_b.reshape(32, TILE)
    for n in range(32):
        out[n, C.A_LAYERS * 20] = enc_b[n]
    out[0, C.A_LAYERS * 20 + 1] = weights.a_head_b.reshape(TILE)
    return out.reshape(96, vec_slots * TILE).contiguous()
