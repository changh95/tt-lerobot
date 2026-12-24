# SPDX-License-Identifier: Apache-2.0
"""PREFIX megakernel host packing for LaWAM (16 layers of Qwen3-VL-2B LM + final RMSNorm)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from . import geometry as G

TILE = 32


def tilize(blocks: torch.Tensor) -> torch.Tensor:
    n = blocks.shape[0]
    return blocks.reshape(n, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(n, 1024)


def untilize(t: torch.Tensor) -> torch.Tensor:
    n = t.shape[0]
    return t.reshape(n, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(n, 32, 32)


def tile_grid(wt: torch.Tensor) -> torch.Tensor:
    k, n = wt.shape
    return wt.reshape(k // TILE, TILE, n // TILE, TILE).permute(0, 2, 1, 3)


def extract_llm_layers(rd: Callable[[str], torch.Tensor], prefix: str = "model.policy_backend.vlm.model.language_model.") -> Tuple[List[Dict[str, torch.Tensor]], torch.Tensor]:
    layers = []
    for i in range(G.N_LAYERS):
        b = f"{prefix}layers.{i}."
        layers.append({
            "wq": rd(b + "self_attn.q_proj.weight"),
            "wk": rd(b + "self_attn.k_proj.weight"),
            "wv": rd(b + "self_attn.v_proj.weight"),
            "wo": rd(b + "self_attn.o_proj.weight"),
            "gate": rd(b + "mlp.gate_proj.weight"),
            "up": rd(b + "mlp.up_proj.weight"),
            "down": rd(b + "mlp.down_proj.weight"),
            "ln1": rd(b + "input_layernorm.weight"),
            "ln2": rd(b + "post_attention_layernorm.weight"),
            "qn": rd(b + "self_attn.q_norm.weight"),
            "kn": rd(b + "self_attn.k_norm.weight"),
        })
    final_norm = rd(prefix + "norm.weight")
    return layers, final_norm


def layer_tiles(lw: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, ...]:
    bf = torch.bfloat16
    qkv = tile_grid(torch.cat([lw["wq"], lw["wk"], lw["wv"]], 0).t().to(bf))
    wo = tile_grid(lw["wo"].t().to(bf))
    wg = tile_grid(lw["gate"].t().to(bf))
    wu = tile_grid(lw["up"].t().to(bf))
    wd = tile_grid(lw["down"].t().to(bf))
    return tuple(t.contiguous() for t in (qkv, wo, wg, wu, wd))


def column_stream(
    lw: Dict[str, torch.Tensor],
    col: G.Column,
    tiles: Optional[Tuple[torch.Tensor, ...]] = None,
    gupk: bool = False,
    vfirst: bool = False,
) -> torch.Tensor:
    bf = torch.bfloat16
    qkv, wo, wg, wu, wd = tiles if tiles is not None else layer_tiles(lw)
    heads = [qkv[:, hh * G.HD_T:(hh + 1) * G.HD_T].reshape(-1, TILE, TILE) for hh in range(col.h0, col.h0 + col.nh)]
    vs = []
    if col.nv:
        v = (G.NQH + G.NKVH) * G.HD_T + col.v0
        vs.append(qkv[:, v:v + col.nv].reshape(-1, TILE, TILE))
    parts = vs + heads if vfirst else heads + vs
    parts.append(wo[:, col.n0:col.n0 + col.nx].reshape(-1, TILE, TILE))
    for fb in range(col.f0, col.f0 + col.nf, 1 if gupk else G.GU_BLK):
        nb = 1 if gupk else min(G.GU_BLK, col.f0 + col.nf - fb)
        parts.append(torch.cat([wg[:, fb:fb + nb], wu[:, fb:fb + nb]], 1).reshape(-1, TILE, TILE))
    parts.append(wd[:, col.n0:col.n0 + col.nx].reshape(-1, TILE, TILE))
    x = torch.cat(parts)
    assert x.shape[0] == col.layer_tiles
    if col.lpad:
        x = torch.cat([x, torch.zeros(col.lpad, TILE, TILE, dtype=bf)])
    return x


def layer_arena(lw: Dict[str, torch.Tensor], g: G.Geometry) -> torch.Tensor:
    """Return ``[8, T_bank, 32, 32]`` page-striped across all 8 DRAM banks (page ``p`` -> bank ``p & 7``, offset ``p >> 3``)."""
    t = layer_tiles(lw)
    tiles = torch.cat([column_stream(lw, c, t, gupk=g.gupk, vfirst=g.kvg) for c in g.cols])
    n_pages = tiles.shape[0] // G.PAGE_TILES
    assert tiles.shape[0] == n_pages * G.PAGE_TILES
    pb = -(-n_pages // 8)
    pad_pages = pb * 8 - n_pages
    if pad_pages:
        tiles = torch.cat([tiles, torch.zeros(pad_pages * G.PAGE_TILES, TILE, TILE, dtype=tiles.dtype)], dim=0)
    return (
        tiles.reshape(pb, 8, G.PAGE_TILES, TILE, TILE)
        .permute(1, 0, 2, 3, 4)
        .contiguous()
        .reshape(8, pb * G.PAGE_TILES, TILE, TILE)
    )


def row_bcast_tiles(v: torch.Tensor) -> torch.Tensor:
    n = v.numel() // TILE
    return v.float().reshape(n, 1, TILE).expand(n, TILE, TILE).contiguous()


def gamma_table(layers: Sequence[Dict[str, torch.Tensor]], final_norm: torch.Tensor, head_dim: int = 128) -> torch.Tensor:
    """``[16 * 136 + 64, 1024]`` fp32 tiles: 16 layers of (g1|g2|qn*head_dim^-0.5|kn) + final RMSNorm weight."""
    out = []
    for lw in layers:
        out += [
            row_bcast_tiles(lw["ln1"]),
            row_bcast_tiles(lw["ln2"]),
            row_bcast_tiles(lw["qn"].float() * (head_dim ** -0.5)),
            row_bcast_tiles(lw["kn"]),
        ]
    out.append(row_bcast_tiles(final_norm))
    return tilize(torch.cat(out).float())


def const_tiles() -> torch.Tensor:
    t = torch.zeros(G.N_CONST, TILE, TILE)
    t[G.C_ONES] = 1.0
    t[G.C_IDENT] = torch.eye(TILE)
    return tilize(t.to(torch.bfloat16))
