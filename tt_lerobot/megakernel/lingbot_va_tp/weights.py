"""Tensor-Parallel weight sharding & per-chip ``east_x`` West/East 4-bank-rotated bfp8 packing (``TP in (2, 4)``).

Exact mathematical sharding for 30-layer Wan2.2-5B DiT (``H=3072 [96t]``, ``F=14336 [448t]``, ``24 heads x 128``):
  - Column-Parallel: ``QKV1`` (``D_TP = 96/TP``), ``Q2`` (``D_TP = 96/TP``), ``FF1`` (``F_TP = 448/TP``)
  - Row-Parallel:    ``O1`` (``D_TP -> 96``), ``O2`` (``D_TP -> 96``), ``FF2`` (``F_TP -> 96``)
  - Bank-Local 4-Bank Rotation: every owner core ``n in 0..95`` is assigned to its nearest 4-bank half
    (exact 48 West / 48 East split across all 8 banks on BOTH Chip 2 ``east_x=5`` and Chip 3 ``east_x=6``!),
    and consecutive K-blocks & columns rotate across ``local_banks[(rank + iq + ij) & 3]`` so all 4 in-flight
    ``W_SLOTS=4`` prefetches hit 4 distinct local DRAM banks in parallel with ZERO cross-chip NoC-0 congestion!
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import N_DRAM_BANKS, TILE
from tt_lerobot.megakernel.fabric_tp.mesh import DramHalves
from tt_lerobot.megakernel.lingbot_va import config as C
from tt_lerobot.megakernel.lingbot_va.weights import (
    WanLayerWeights,
    row_bcast_tiles,
    w_tiles,
)


def owner_is_west(n: int, ncol: int = 11) -> bool:
    """Exact 48/48 West/East owner partition for ``n in 0..95`` (zero-crossing locality on east_x=5 AND east_x=6!)."""
    x, y = n % ncol, n // ncol
    if ncol == 11:
        return (x < 5) or (x == 5 and y < 3)
    return x < 6


def _half_ranks_and_quads(n_lo: int, n_hi: int, ncol: int = 11) -> Tuple[List[Tuple[bool, int]], int]:
    """Return ``([(is_west, rank_in_half) for n in n_lo..n_hi-1], quads_per_half)``."""
    wr = 0
    er = 0
    info: List[Tuple[bool, int]] = []
    for n in range(n_lo, n_hi):
        if owner_is_west(n, ncol):
            info.append((True, wr))
            wr += 1
        else:
            info.append((False, er))
            er += 1
    nh_pad4 = ((max(wr, er) + 3) // 4) * 4
    return info, nh_pad4 // 4


def _pack_we_rotated_region(
    wt_list: Sequence[torch.Tensor],
    *,
    n_lo: int,
    n_hi: int,
    pc: int,
    west_banks: Tuple[int, ...],
    east_banks: Tuple[int, ...],
    ncol: int = 11,
) -> torch.Tensor:
    """Pack ``n_cols = len(wt_list)`` weight matrices (each ``[Kt, n_hi - n_lo, 32, 32]`` tiles) into 8 local banks.

    For owner ``n = n_lo + idx`` with half ``h`` and half-rank ``r``, K-block ``iq``, col ``ij``:
      - ``bank = (west_banks if h == West else east_banks)[(r + iq + ij) & 3]``
      - ``slot = (iq * n_cols + ij) * quads + (r >> 2)``
    Returns ``[8, slots_per_bank * pc, 32, 32]`` bf16.
    """
    n_cols = len(wt_list)
    kt = int(wt_list[0].shape[0])
    n_own = n_hi - n_lo
    assert kt % pc == 0, (kt, pc)
    n_kb = kt // pc
    info, quads = _half_ranks_and_quads(n_lo, n_hi, ncol=ncol)
    slots_per_bank = n_kb * n_cols * quads

    buf = torch.zeros(N_DRAM_BANKS, slots_per_bank, pc, TILE, TILE, dtype=torch.bfloat16)
    for ij, wt in enumerate(wt_list):
        assert int(wt.shape[0]) == kt and int(wt.shape[1]) == n_own, (wt.shape, kt, n_own)
        wt_kb = wt.reshape(n_kb, pc, n_own, TILE, TILE)
        for idx in range(n_own):
            is_w, r = info[idx]
            banks = west_banks if is_w else east_banks
            quad = r >> 2
            for iq in range(n_kb):
                bank = banks[(r + iq + ij) & 3]
                slot = (iq * n_cols + ij) * quads + quad
                buf[bank, slot] = wt_kb[iq, :, idx]
    return buf.reshape(N_DRAM_BANKS, slots_per_bank * pc, TILE, TILE).contiguous()


def pack_layer_tp_bfp8_arena(
    lay: WanLayerWeights,
    coord: int,
    tp_size: int,
    *,
    west_banks: Tuple[int, ...] = (0, 1, 2, 3),
    east_banks: Tuple[int, ...] = (4, 5, 6, 7),
    ncol: int = 11,
) -> torch.Tensor:
    """Pack ONE TP-sharded Wan2.2 DiT layer into a per-chip West/East 4-bank-rotated ``[8, T_per_bank, 32, 32]`` arena.

    Regions (exact match to ``lva_tp_defs.hpp`` byte offsets!):
      1. ``QKV1_QK``  : ``n in [0..D_TP)``,      ``n_kb=6``,  ``cols=2`` (Q, K), ``pc=16``
      2. ``QKV1_V``   : ``n in [D_TP..2*D_TP)``, ``n_kb=6``,  ``cols=1`` (V),    ``pc=16``
      3. ``O1``       : ``n in [0..96)``,        ``n_kb=3``,  ``cols=1``,        ``pc=K_BLOCK_O``
      4. ``Q2``       : ``n in [0..D_TP)``,      ``n_kb=6``,  ``cols=1``,        ``pc=16``
      5. ``O2``       : ``n in [0..96)``,        ``n_kb=3``,  ``cols=1``,        ``pc=K_BLOCK_O``
      6. ``FF1_BASE`` : ``n in [0..96)``,        ``n_kb=6``,  ``cols=F_TP//96``, ``pc=16``
      7. ``FF1_REM``  : ``n in [0..F_TP%96)``,   ``n_kb=6``,  ``cols=1``,        ``pc=16``
      8. ``FF2``      : ``n in [0..96)``,        ``n_kb=F_TP//16``, ``cols=1``,  ``pc=16``
    """
    assert tp_size in (2, 4), tp_size
    assert 0 <= coord < tp_size, (coord, tp_size)

    pc = C.K_BLOCK
    pc_o = 8 if tp_size == 4 else C.K_BLOCK
    h_tp = C.HIDDEN_DIM // tp_size
    f_tp = C.FFN_DIM // tp_size
    d_tp = C.D_T // tp_size
    f_tp_t = C.F_T // tp_size
    h0, h1 = coord * h_tp, (coord + 1) * h_tp
    f0, f1 = coord * f_tp, (coord + 1) * f_tp

    kw = dict(west_banks=west_banks, east_banks=east_banks, ncol=ncol)

    wt_q = w_tiles(lay.w_q1[:, h0:h1].contiguous())
    wt_k = w_tiles(lay.w_k1[:, h0:h1].contiguous())
    wt_v = w_tiles(lay.w_v1[:, h0:h1].contiguous())
    r_qk = _pack_we_rotated_region([wt_q, wt_k], n_lo=0, n_hi=d_tp, pc=pc, **kw)
    r_v = _pack_we_rotated_region([wt_v], n_lo=d_tp, n_hi=2 * d_tp, pc=pc, **kw)

    r_o1 = _pack_we_rotated_region([w_tiles(lay.w_o1[h0:h1, :].contiguous())], n_lo=0, n_hi=C.D_T, pc=pc_o, **kw)
    r_q2 = _pack_we_rotated_region([w_tiles(lay.w_q2_folded[:, h0:h1].contiguous())], n_lo=0, n_hi=d_tp, pc=pc, **kw)
    r_o2 = _pack_we_rotated_region([w_tiles(lay.w_o2[h0:h1, :].contiguous())], n_lo=0, n_hi=C.D_T, pc=pc_o, **kw)

    wt_ff1 = w_tiles(lay.w_ff1[:, f0:f1].contiguous())  # [96, F_TP, 32, 32]
    base_cols = f_tp_t // C.D_T  # 2 for TP=2, 1 for TP=4
    rem_cols = f_tp_t - base_cols * C.D_T  # 32 for TP=2, 16 for TP=4
    ff1_base_list = [wt_ff1[:, j * C.D_T : (j + 1) * C.D_T] for j in range(base_cols)]
    r_ff1_base = _pack_we_rotated_region(ff1_base_list, n_lo=0, n_hi=C.D_T, pc=pc, **kw)
    r_ff1_rem = _pack_we_rotated_region(
        [wt_ff1[:, base_cols * C.D_T : base_cols * C.D_T + rem_cols]], n_lo=0, n_hi=rem_cols, pc=pc, **kw
    )

    r_ff2 = _pack_we_rotated_region([w_tiles(lay.w_ff2[f0:f1, :].contiguous())], n_lo=0, n_hi=C.D_T, pc=pc, **kw)

    return torch.cat([r_qk, r_v, r_o1, r_q2, r_o2, r_ff1_base, r_ff1_rem, r_ff2], dim=1).contiguous()


def pack_layer_tp_arenas_all_chips(
    lay: WanLayerWeights,
    tp_size: int,
    *,
    halves: Sequence[DramHalves],
    ncol: int = 11,
) -> List[torch.Tensor]:
    """Pack one layer for every chip ``0 .. tp_size-1`` using each chip's exact ``west_banks`` / ``east_banks``."""
    assert len(halves) == tp_size
    return [
        pack_layer_tp_bfp8_arena(
            lay,
            h.coord,
            tp_size,
            west_banks=h.west_banks,
            east_banks=h.east_banks,
            ncol=ncol,
        )
        for h in halves
    ]


def pack_layer_tp_vec_tiles(layers: Sequence[WanLayerWeights], coord: int, tp_size: int) -> torch.Tensor:
    """Pack per-layer, per-owner-core ``15`` bf16 bias/norm tiles for TP rank ``coord`` -> ``[30*96*15*32, 32]``."""
    assert tp_size in (2, 4), tp_size
    d_tp = C.D_T // tp_size
    f_tp = C.F_T // tp_size
    h_tp = d_tp * TILE
    ff_tp = f_tp * TILE
    h0, h1 = coord * h_tp, (coord + 1) * h_tp
    f0, f1 = coord * ff_tp, (coord + 1) * ff_tp
    max_j = (f_tp + C.D_T - 1) // C.D_T

    out = torch.zeros(len(layers), C.D_T, 15, TILE, TILE, dtype=torch.bfloat16)
    for l, lay in enumerate(layers):
        out[l, :d_tp, 0] = row_bcast_tiles(lay.b_q1[h0:h1])
        out[l, :d_tp, 1] = row_bcast_tiles(lay.b_k1[h0:h1])
        out[l, :d_tp, 3] = row_bcast_tiles(lay.w_norm_q1_scaled[h0:h1])
        out[l, :d_tp, 4] = row_bcast_tiles(lay.w_norm_k1[h0:h1])
        out[l, :d_tp, 6] = row_bcast_tiles(lay.b_q2_folded[h0:h1])
        out[l, :d_tp, 7] = row_bcast_tiles(lay.w_norm_q2_scaled[h0:h1])
        out[l, d_tp : 2 * d_tp, 2] = row_bcast_tiles(lay.b_v1[h0:h1])
        out[l, :, 5] = row_bcast_tiles(lay.b_o1)
        out[l, :, 8] = row_bcast_tiles(lay.b_o2)
        out[l, :, 9] = row_bcast_tiles(lay.b_ff2)

        bff1_t = row_bcast_tiles(lay.b_ff1[f0:f1])
        for j in range(max_j):
            rem = f_tp - j * C.D_T
            if rem <= 0:
                break
            n_max = min(C.D_T, rem)
            out[l, :n_max, 10 + j] = bff1_t[j * C.D_T : j * C.D_T + n_max]

    return out.reshape(-1, TILE).contiguous()


def shard_text_kv_for_tp(
    k_pos: torch.Tensor,
    v_pos: torch.Tensor,
    k_neg: torch.Tensor,
    v_neg: torch.Tensor,
    tp_size: int,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    assert tp_size in (2, 4), tp_size
    h_tp = C.NUM_HEADS // tp_size
    k_shards: List[torch.Tensor] = []
    v_shards: List[torch.Tensor] = []
    for c in range(tp_size):
        h0, h1 = c * h_tp, (c + 1) * h_tp
        kc = torch.stack([k_pos[:, h0:h1], k_neg[:, h0:h1]], dim=1).reshape(1, -1, C.HEAD_DIM).contiguous()
        vc = torch.stack([v_pos[:, h0:h1], v_neg[:, h0:h1]], dim=1).reshape(1, -1, C.HEAD_DIM).contiguous()
        k_shards.append(kc)
        v_shards.append(vc)
    return k_shards, v_shards
