"""Tensor-Parallel weight sharding & per-chip ``east_x`` 8-bank Blackhole bfp8 packing for ``TP in (2, 4)``."""

from __future__ import annotations

from typing import List, Tuple

import torch

from tt_lerobot.megakernel.common import TILE
from tt_lerobot.megakernel.cosmos3_nano import config as C
from tt_lerobot.megakernel.cosmos3_nano.weights import (
    GenLayerWeights,
    PrefixLayerWeights,
    pack_we_banklocal_8bank_arena,
)
from tt_lerobot.megakernel.fabric_tp.mesh import DramHalves, split_we


def build_qkv_tp_we_order(
    tp_size: int,
    ncol: int = 11,
    east_x: int = 6,
) -> Tuple[List[int], List[int]]:
    """Build local QKV quad order for ``TP in (2, 4)`` under 50/50 West/East split.

    Local head codes:
      - ``0 .. H_Q_TP - 1``: Q heads (``16`` for TP=2, ``8`` for TP=4)
      - ``32 .. 32 + H_KV_TP - 1``: K heads (``4`` for TP=2, ``2`` for TP=4)
      - ``40 .. 40 + H_KV_TP - 1``: V heads (``4`` for TP=2, ``2`` for TP=4)

    Places K and V heads on the highest columns (``ncol-1`` down to ``ncol-4``) so every K/V write
    targets columns ``0 .. ATTN_COLS - 1`` with zero self-loopback on both ``east_x=5`` and ``east_x=6``.
    Returns ``(order_indices_into_local_qkv, per_col_packed_u32)``.
    """
    assert tp_size in (2, 4), tp_size
    hq = C.NUM_Q_HEADS // tp_size
    hkv = C.NUM_KV_HEADS // tp_size
    total = hq + 2 * hkv  # 24 for TP=2, 12 for TP=4

    col_quads: List[List[int]] = [[] for _ in range(ncol)]
    col_caps = [split_we(total, x, ncol, east_x)[1] for x in range(ncol)]

    if tp_size == 2:
        # 4 K heads (32..35) + 4 V heads (40..43) across cols ncol-1 .. ncol-4 (each has cap >= 2!)
        kv_groups = [
            (ncol - 1, [34, 35]),  # K2, K3 -> attn cols 4..7
            (ncol - 2, [32, 33]),  # K0, K1 -> attn cols 0..3
            (ncol - 3, [42, 43]),  # V2, V3 -> attn cols 4..7
            (ncol - 4, [40, 41]),  # V0, V1 -> attn cols 0..3
        ]
    else:
        # TP=4: 2 K heads (32..33) + 2 V heads (40..41) across cols ncol-1 .. ncol-4 (each has cap >= 1!)
        kv_groups = [
            (ncol - 1, [33]),  # K1 -> attn cols 2..3
            (ncol - 2, [32]),  # K0 -> attn cols 0..1
            (ncol - 3, [41]),  # V1 -> attn cols 2..3
            (ncol - 4, [40]),  # V0 -> attn cols 0..1
        ]

    for cx, codes in kv_groups:
        col_quads[cx].extend(codes)

    q_next = 0
    for x in range(ncol):
        rem = col_caps[x] - len(col_quads[x])
        assert rem >= 0, (tp_size, ncol, east_x, x, col_caps[x], col_quads[x])
        if rem > 0:
            col_quads[x] = list(range(q_next, q_next + rem)) + col_quads[x]
            q_next += rem
    assert q_next == hq, (q_next, hq)

    # Convert codes -> dense indices into local [Q(hq) | K(hkv) | V(hkv)]
    order: List[int] = []
    packed: List[int] = []
    for x in range(ncol):
        word = 0
        assert len(col_quads[x]) <= 5, col_quads[x]
        for s, code in enumerate(col_quads[x]):
            word |= (int(code) & 63) << (6 * s)
            if code < 32:
                order.append(code)
            elif code < 40:
                order.append(hq + (code - 32))
            else:
                order.append(hq + hkv + (code - 40))
        packed.append(word)
    assert len(order) == total and len(set(order)) == total
    return order, packed


def slice_and_permute_qkv_for_coord(
    w_qkv_full: torch.Tensor,
    coord: int,
    tp_size: int,
    ncol: int,
    east_x: int,
) -> torch.Tensor:
    """Slice ``[4096, 6144]`` full QKV weight for TP rank ``coord`` and permute to ``build_qkv_tp_we_order``."""
    k, n = w_qkv_full.shape
    assert n == C.NQKV_T * TILE, (k, n)
    q_dim = C.NUM_Q_HEADS * C.HEAD_DIM       # 4096
    kv_dim = C.NUM_KV_HEADS * C.HEAD_DIM     # 1024
    q_per = q_dim // tp_size
    kv_per = kv_dim // tp_size

    wq = w_qkv_full[:, coord * q_per : (coord + 1) * q_per]
    wk = w_qkv_full[:, q_dim + coord * kv_per : q_dim + (coord + 1) * kv_per]
    wv = w_qkv_full[:, q_dim + kv_dim + coord * kv_per : q_dim + kv_dim + (coord + 1) * kv_per]
    local_qkv = torch.cat([wq, wk, wv], dim=1)

    hq = C.NUM_Q_HEADS // tp_size
    hkv = C.NUM_KV_HEADS // tp_size
    total_heads = hq + 2 * hkv
    order, _ = build_qkv_tp_we_order(tp_size, ncol=ncol, east_x=east_x)
    heads = local_qkv.reshape(k, total_heads, C.HEAD_DIM)
    return heads[:, order, :].reshape(k, total_heads * C.HEAD_DIM).contiguous()


def pack_prefix_layer_tp_arenas(
    lay: PrefixLayerWeights,
    layer_idx: int,
    halves: List[DramHalves],
    ncol: int = 11,
) -> List[torch.Tensor]:
    """Shard & pack one Understanding layer across all ``tp_size`` chips using each chip's exact ``east_x``."""
    tp_size = len(halves)
    assert tp_size in (2, 4)
    hq = C.NUM_Q_HEADS // tp_size
    hkv = C.NUM_KV_HEADS // tp_size
    qkv_ng = hq + 2 * hkv              # 24 (TP=2) or 12 (TP=4)
    gu_ng = (C.I_T // tp_size) // 4    # 48 (TP=2) or 24 (TP=4)
    o_pc = 16 if tp_size == 2 else 8
    down_pc = 24

    q_per = C.HIDDEN_SIZE // tp_size
    gu_per = (2 * C.INTERMEDIATE_SIZE) // tp_size
    i_per = C.INTERMEDIATE_SIZE // tp_size

    arenas: List[torch.Tensor] = []
    for h in halves:
        c = h.coord
        w_qkv_c = slice_and_permute_qkv_for_coord(lay.w_qkv, c, tp_size, ncol=ncol, east_x=h.east_x)
        ops = [(w_qkv_c, qkv_ng, 16, 4)]
        if layer_idx < C.NUM_LAYERS - 1:
            assert lay.w_o is not None and lay.w_gu is not None and lay.w_down is not None
            w_o_c = lay.w_o[c * q_per : (c + 1) * q_per, :].contiguous()
            w_gu_c = lay.w_gu[:, c * gu_per : (c + 1) * gu_per].contiguous()
            w_down_c = lay.w_down[c * i_per : (c + 1) * i_per, :].contiguous()
            ops.extend(
                [
                    (w_o_c, C.D_T // 2, o_pc, 2),
                    (w_gu_c, gu_ng, 8, 8),
                    (w_down_c, C.D_T // 2, down_pc, 2),
                ]
            )
        arenas.append(
            pack_we_banklocal_8bank_arena(
                ops,
                ncol=ncol,
                east_x=h.east_x,
                west_banks=h.west_banks,
                east_banks=h.east_banks,
            )
        )
    return arenas


def pack_gen_layer_tp_arenas(
    lay: GenLayerWeights,
    halves: List[DramHalves],
    ncol: int = 11,
) -> List[torch.Tensor]:
    """Shard & pack one Generation layer across all ``tp_size`` chips using each chip's exact ``east_x``."""
    tp_size = len(halves)
    assert tp_size in (2, 4)
    hq = C.NUM_Q_HEADS // tp_size
    hkv = C.NUM_KV_HEADS // tp_size
    qkv_ng = hq + 2 * hkv
    gu_ng = (C.I_T // tp_size) // 4
    o_pc = 16 if tp_size == 2 else 8
    down_pc = 24

    q_per = C.HIDDEN_SIZE // tp_size
    gu_per = (2 * C.INTERMEDIATE_SIZE) // tp_size
    i_per = C.INTERMEDIATE_SIZE // tp_size

    arenas: List[torch.Tensor] = []
    for h in halves:
        c = h.coord
        w_qkv_c = slice_and_permute_qkv_for_coord(lay.w_qkv, c, tp_size, ncol=ncol, east_x=h.east_x)
        w_o_c = lay.w_o[c * q_per : (c + 1) * q_per, :].contiguous()
        w_gu_c = lay.w_gu[:, c * gu_per : (c + 1) * gu_per].contiguous()
        w_down_c = lay.w_down[c * i_per : (c + 1) * i_per, :].contiguous()
        arenas.append(
            pack_we_banklocal_8bank_arena(
                [
                    (w_qkv_c, qkv_ng, 16, 4),
                    (w_o_c, C.D_T // 2, o_pc, 2),
                    (w_gu_c, gu_ng, 8, 8),
                    (w_down_c, C.D_T // 2, down_pc, 2),
                ],
                ncol=ncol,
                east_x=h.east_x,
                west_banks=h.west_banks,
                east_banks=h.east_banks,
            )
        )
    return arenas
