# SPDX-License-Identifier: Apache-2.0
"""DINOV3 megakernel host packing (11-layer DINOv3 ViT-B/16 with LayerScale & LayerNorm folding)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..config import DINOV3_ACTIVE_LAYERS, DINOV3_HEAD_DIM, DINOV3_HIDDEN, MASK_NEG
from ..preprocess import dinov3_rope_table_padded
from . import geometry as G

TILE = 32
ATT_SCALE = DINOV3_HEAD_DIM ** -0.5  # 1/8 exact


def tilize(blocks: torch.Tensor) -> torch.Tensor:
    n = blocks.shape[0]
    return blocks.reshape(n, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(n, 1024)


def untilize(t: torch.Tensor) -> torch.Tensor:
    n = t.shape[0]
    return t.reshape(n, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(n, 32, 32)


def tile_grid(wt: torch.Tensor) -> torch.Tensor:
    k, n = wt.shape
    return wt.reshape(k // TILE, TILE, n // TILE, TILE).permute(0, 2, 1, 3)


def _ext(row0: torch.Tensor, row1: Optional[torch.Tensor] = None) -> torch.Tensor:
    e = torch.zeros(TILE, row0.numel(), dtype=torch.float32)
    e[0] = row0.float()
    if row1 is not None:
        e[1] = row1.float()
    return e


def _round_bfp8(w: torch.Tensor) -> torch.Tensor:
    """Emulate exact bfloat8_b per-16-element tile-face row shared-exponent quantization for exact LN colsum."""
    k, n = w.shape
    t = w.float().reshape(k // 16, 16, n // 16, 16).permute(0, 2, 1, 3)
    amax = t.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0
    exp = torch.where(nz, torch.floor(torch.log2(torch.where(nz, amax, torch.ones_like(amax)))), torch.zeros_like(amax))
    step = torch.ldexp(torch.ones_like(exp), (exp - 6).to(torch.int32))
    q = torch.where(nz, torch.round(t / step).clamp(-127.0, 127.0) * step, torch.zeros_like(t))
    return q.permute(0, 2, 1, 3).reshape(k, n)


def _ln_fold(
    wt: torch.Tensor,
    b: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    col_scale: Optional[torch.Tensor] = None,
    wdtype=torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    wt, b, g, beta = wt.float(), b.float(), g.float(), beta.float()
    wf = g[:, None] * wt
    bias = beta @ wt + b
    if col_scale is not None:
        wf = wf * col_scale[None]
        bias = bias * col_scale
    wq = _round_bfp8(wf)
    return wf.to(wdtype), _ext(wq.sum(0), bias)


def fold_dinov3(
    rd: Callable[[str], torch.Tensor],
    prefix: str = "model.policy_backend.lam.vision_encoder.model.",
    wdtype=torch.bfloat16,
) -> Dict:
    f = lambda n: rd(prefix + n).float()
    out: Dict = {}
    # Patch embed: [768, 3, 16, 16] -> [768, 768] transposed to [K=768, N=768]
    out["patch"] = f("embeddings.patch_embeddings.weight").reshape(DINOV3_HIDDEN, DINOV3_HIDDEN).t().contiguous().to(wdtype)
    posb = torch.zeros(288, DINOV3_HIDDEN, dtype=torch.float32)
    posb[:256] = f("embeddings.patch_embeddings.bias")[None]
    posb[256] = f("embeddings.cls_token").reshape(DINOV3_HIDDEN)
    posb[257:261] = f("embeddings.register_tokens").reshape(4, DINOV3_HIDDEN)
    out["posb"] = posb
    out["rope"] = dinov3_rope_table_padded()  # [288, 128] fp32

    qscale = torch.ones(3 * DINOV3_HIDDEN, dtype=torch.float32)
    qscale[:DINOV3_HIDDEN] = ATT_SCALE

    blocks = []
    for i in range(DINOV3_ACTIVE_LAYERS):
        p = f"model.layer.{i}."
        wq_w = torch.cat([
            f(p + "attention.q_proj.weight"),
            f(p + "attention.k_proj.weight"),
            f(p + "attention.v_proj.weight"),
        ], dim=0).t()
        wq_b = torch.cat([
            f(p + "attention.q_proj.bias"),
            torch.zeros(DINOV3_HIDDEN, dtype=torch.float32),  # k_proj has no bias
            f(p + "attention.v_proj.bias"),
        ], dim=0)
        wq, xq = _ln_fold(wq_w, wq_b, f(p + "norm1.weight"), f(p + "norm1.bias"), qscale, wdtype)

        # Fold LayerScale1 into o_proj
        ls1 = f(p + "layer_scale1.lambda1")
        wo_w = f(p + "attention.o_proj.weight").t() * ls1[None, :]
        wo_b = f(p + "attention.o_proj.bias") * ls1

        w1, x1 = _ln_fold(
            f(p + "mlp.up_proj.weight").t(), f(p + "mlp.up_proj.bias"),
            f(p + "norm2.weight"), f(p + "norm2.bias"), None, wdtype
        )

        # Fold LayerScale2 into down_proj
        ls2 = f(p + "layer_scale2.lambda1")
        w2_w = f(p + "mlp.down_proj.weight").t() * ls2[None, :]
        w2_b = f(p + "mlp.down_proj.bias") * ls2

        blocks.append({
            "qkv": wq, "qkv_x": xq,
            "proj": wo_w.to(wdtype), "proj_x": _ext(wo_b),
            "fc1": w1, "fc1_x": x1,
            "fc2": w2_w.to(wdtype), "fc2_x": _ext(w2_b),
        })
    out["blocks"] = blocks
    return out


def _tg(w: torch.Tensor, x: Optional[torch.Tensor] = None) -> torch.Tensor:
    if x is not None:
        w = torch.cat([w.float(), x.float()], 0)
    return tile_grid(w.to(torch.bfloat16))


def _pad(parts: List[torch.Tensor], tiles: int) -> torch.Tensor:
    x = torch.cat([p.reshape(-1, TILE, TILE) for p in parts])
    assert x.shape[0] == tiles, (x.shape, tiles)
    pad = -(-tiles // G.PAGE_TILES) * G.PAGE_TILES - tiles
    if pad:
        x = torch.cat([x, torch.zeros(pad, TILE, TILE, dtype=x.dtype)])
    return x


def patch_stream(w: Dict, col: G.Column) -> torch.Tensor:
    t = _tg(w["patch"])
    return _pad([t[:, col.n0:col.n0 + col.nx]], col.patch_tiles)


def block_tiles(b: Dict) -> Tuple[torch.Tensor, ...]:
    return (_tg(b["qkv"], b["qkv_x"]), _tg(b["proj"], b["proj_x"]), _tg(b["fc1"], b["fc1_x"]), _tg(b["fc2"], b["fc2_x"]))


def block_stream(b: Dict, col: G.Column, tiles: Optional[Tuple[torch.Tensor, ...]] = None) -> torch.Tensor:
    q, pr, f1, f2 = tiles if tiles is not None else block_tiles(b)
    parts = [q[:, u * G.HD_T:(u + 1) * G.HD_T] for u in range(col.h0, col.h0 + col.nh)]
    parts.append(pr[:, col.n0:col.n0 + col.nx])
    for fb in range(col.f0, col.f0 + col.nf, G.FB):
        parts.append(f1[:, fb:min(fb + G.FB, col.f0 + col.nf)])
    parts.append(f2[:, col.n0:col.n0 + col.nx])
    return _pad(parts, col.block_tiles)


def arena(streams: Sequence[torch.Tensor]) -> torch.Tensor:
    """Return ``[8, T_bank, 32, 32]`` page-striped across all 8 DRAM banks (page ``p`` -> bank ``p & 7``, offset ``p >> 3``)."""
    tiles = torch.cat(list(streams), dim=0)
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


def block_arena(b: Dict, g: G.Geometry) -> torch.Tensor:
    t = block_tiles(b)
    return arena([block_stream(b, c, t) for c in g.cols])


def const_tiles() -> torch.Tensor:
    t = torch.zeros(G.N_CONST, TILE, TILE)
    t[G.C_ONES] = 1.0
    t[G.C_IDENT] = torch.eye(TILE)
    t[G.C_E0][:, 0] = 1.0
    t[G.C_L0][:, 0:8] = 1.0
    t[G.C_L1][:, 8:16] = 1.0
    t[G.C_B0][0, :] = 1.0 / float(DINOV3_HIDDEN)
    t[G.C_B1][8, :] = 1.0 / float(DINOV3_HIDDEN)
    t[G.C_DM][0, 0] = -1.0
    t[G.C_DS][0, 1] = 1.0
    t[G.C_MASK8][:, 5:] = MASK_NEG  # rows 256..260 (cols 0..4) valid, rows 261..287 masked
    return tilize(t.to(torch.bfloat16))
