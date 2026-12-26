# SPDX-License-Identifier: Apache-2.0
"""Host weight packing for GR00T-N1.7 Stage 2A (GR00T_PREFIX, 16L Qwen3-VL-2B LM, NO final RMSNorm)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..config import PREFIX_LLM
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


def extract_llm_layers(
    rd: Callable[[str], torch.Tensor],
    prefix: str = PREFIX_LLM,
) -> List[Dict[str, torch.Tensor]]:
    layers: List[Dict[str, torch.Tensor]] = []
    for i in range(G.N_LAYERS):
        b = f"{prefix}layers.{i}."
        layers.append(
            {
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
            }
        )
    return layers


def layer_tiles(lw: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, ...]:
    bf = torch.bfloat16
    qkv = tile_grid(torch.cat([lw["wq"], lw["wk"], lw["wv"]], 0).t().to(bf))
    wo = tile_grid(lw["wo"].t().to(bf))
    wg = tile_grid(lw["gate"].t().to(bf))
    wu = tile_grid(lw["up"].t().to(bf))
    wd = tile_grid(lw["down"].t().to(bf))
    return tuple(t.contiguous() for t in (qkv, wo, wg, wu, wd))


def _pair_stream(w_grid: torch.Tensor, c0: int, nc: int) -> List[torch.Tensor]:
    """Emit [K, nc] in power-of-2 col pairs (ct=2 chunks + trailing ct=1 if odd) matching gp_trisc mmw_r2."""
    parts: List[torch.Tensor] = []
    j = 0
    while j < nc:
        nb = 2 if (nc - j >= 2) else 1
        parts.append(w_grid[:, c0 + j : c0 + j + nb].reshape(-1, TILE, TILE))
        j += nb
    return parts


def column_stream(
    lw: Dict[str, torch.Tensor],
    col: G.Column,
    tiles: Optional[Tuple[torch.Tensor, ...]] = None,
) -> torch.Tensor:
    bf = torch.bfloat16
    qkv, wo, wg, wu, wd = tiles if tiles is not None else layer_tiles(lw)
    parts: List[torch.Tensor] = []
    # 1. Q/K heads (ct=4 each)
    for hh in range(col.h0, col.h0 + col.nh):
        parts.append(qkv[:, hh * G.HD_T : (hh + 1) * G.HD_T].reshape(-1, TILE, TILE))
    # 2. V col-tiles (ct=2 + optional ct=1)
    if col.nv > 0:
        v_base = (G.NQH + G.NKVH) * G.HD_T + col.v0
        parts.extend(_pair_stream(qkv, v_base, col.nv))
    # 3. O projection (ct=2 pairs + optional ct=1)
    parts.extend(_pair_stream(wo, col.n0, col.nx))
    # 4. Gate+Up: 1 f-tile at a time interleaved [Wg[k, f], Wu[k, f]] (ct=2!)
    for f in range(col.f0, col.f0 + col.nf):
        parts.append(torch.stack([wg[:, f], wu[:, f]], dim=1).reshape(-1, TILE, TILE))
    # 5. Down projection (ct=2 pairs + optional ct=1)
    parts.extend(_pair_stream(wd, col.n0, col.nx))
    x = torch.cat(parts, dim=0)
    assert x.shape[0] == col.layer_tiles, (x.shape[0], col.layer_tiles)
    if col.lpad:
        x = torch.cat([x, torch.zeros(col.lpad, TILE, TILE, dtype=bf)], dim=0)
    return x


def layer_arena(lw: Dict[str, torch.Tensor], g: G.Geometry) -> torch.Tensor:
    """Return ``[8, T_bank, 32, 32]`` page-striped across all 8 DRAM banks."""
    t = layer_tiles(lw)
    tiles = torch.cat([column_stream(lw, c, t) for c in g.cols], dim=0)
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


def gamma_table(layers: Sequence[Dict[str, torch.Tensor]], g: G.Geometry, head_dim: int = 128) -> torch.Tensor:
    """Compact per-column ``[C * GAM_TILES * 32, 32]`` bf16 BroadcastType::ROW table (all 16 layers resident in L1!)."""
    rows_per_col = G.GAM_TILES * TILE  # 320 = 16 layers * (6 g1 + 6 g2 + 4 gq + 4 gk)
    out = torch.zeros(len(g.cols), rows_per_col, TILE, dtype=torch.bfloat16)
    scale = float(head_dim) ** -0.5
    for l, lw in enumerate(layers):
        g1 = lw["ln1"].reshape(G.D_T, TILE).to(torch.bfloat16)
        g2 = lw["ln2"].reshape(G.D_T, TILE).to(torch.bfloat16)
        gq = (lw["qn"].float() * scale).reshape(G.HD_T, TILE).to(torch.bfloat16)
        gk = lw["kn"].reshape(G.HD_T, TILE).to(torch.bfloat16)
        base = l * G.GAM_PER_LAYER
        for col in g.cols:
            out[col.x, base + G.GAM_G1 : base + G.GAM_G1 + col.nx] = g1[col.n0 : col.n0 + col.nx]
            out[col.x, base + G.GAM_G2 : base + G.GAM_G2 + col.nx] = g2[col.n0 : col.n0 + col.nx]
            out[col.x, base + G.GAM_GQ : base + G.GAM_GQ + G.HD_T] = gq
            out[col.x, base + G.GAM_GK : base + G.GAM_GK + G.HD_T] = gk
    return out.reshape(len(g.cols) * rows_per_col, TILE).contiguous()


def const_tiles() -> torch.Tensor:
    t = torch.zeros(G.N_CONST, TILE, TILE, dtype=torch.float32)
    t[G.C_ONES] = 1.0
    t[G.C_IDENT] = torch.eye(TILE)
    t[G.C_L0, :, 0] = 1.0
    t[G.C_L1, :, 1] = 1.0
    t[G.C_B0, 0, :] = 1.0 / 2048.0
    t[G.C_B1, 1, :] = 1.0 / 2048.0
    t[G.C_ZERO] = 0.0
    tril = torch.tril(torch.ones(TILE, TILE, dtype=torch.bool))
    t[G.C_CAUSAL].masked_fill_(~tril, -1e9)
    return tilize(t.to(torch.bfloat16))
