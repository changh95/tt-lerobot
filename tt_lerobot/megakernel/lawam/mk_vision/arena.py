# SPDX-License-Identifier: Apache-2.0
"""VISION megakernel host side for LaWAM (Qwen3-VL-2B 24L ViT + DeepStack merger)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..config import (
    QWEN_VISION_DEPTH,
    QWEN_VISION_GRID_SIDE,
    QWEN_VISION_HEAD_DIM,
    QWEN_VISION_HIDDEN,
    QWEN_VISION_MERGE,
    QWEN_VISION_ROPE_THETA,
    QWEN_VISION_TEMPORAL_PATCH,
)
from ..preprocess import fold_temporal_patch_weight, vision_pos_embeds, vision_rope_tables
from . import geometry as G

TILE = 32
HEAD_DIM = QWEN_VISION_HEAD_DIM
ATT_SCALE = HEAD_DIM ** -0.5


def tilize(blocks: torch.Tensor) -> torch.Tensor:
    n = blocks.shape[0]
    return blocks.reshape(n, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(n, 1024)


def untilize(t: torch.Tensor) -> torch.Tensor:
    n = t.shape[0]
    return t.reshape(n, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(n, 32, 32)


def rope_table(cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = cos.shape[-1] // 2
    sgn = torch.ones(cos.shape[-1], dtype=torch.float32)
    sgn[:half] = -1.0
    return torch.cat([cos.float(), sin.float() * sgn], -1)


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
    t = w.float().reshape(k // 16, 16, n // 16, 16).permute(0, 2, 1, 3)  # [kt*2, nt*2, 16, 16]
    # Each row of 16 elements in a 16x16 face shares one 8-bit exponent and rounds mantissa to 7 bits
    amax = t.abs().amax(dim=-1, keepdim=True)
    # Power-of-two exponent of amax: floor(log2(amax))
    nz = amax > 0
    exp = torch.where(nz, torch.floor(torch.log2(torch.where(nz, amax, torch.ones_like(amax)))), torch.zeros_like(amax))
    step = torch.ldexp(torch.ones_like(exp), (exp - 6).to(torch.int32))  # 7-bit signed mantissa (6 frac bits below leading 1)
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


def fold_vision(rd: Callable[[str], torch.Tensor], prefix: str = "model.policy_backend.vlm.model.visual.", wdtype=torch.bfloat16) -> Dict:
    f = lambda n: rd(prefix + n).float()
    out: Dict = {}
    pw = f("patch_embed.proj.weight")
    out["patch"] = fold_temporal_patch_weight(pw, QWEN_VISION_TEMPORAL_PATCH).t().contiguous().to(wdtype)
    grid = torch.tensor([[1, 16, 16], [1, 16, 16]])
    pos = vision_pos_embeds(f("pos_embed.weight"), grid, QWEN_VISION_GRID_SIDE, QWEN_VISION_MERGE)
    out["posb"] = (pos + f("patch_embed.proj.bias")[None]).float()
    cos, sin = vision_rope_tables(torch.tensor([[1, 16, 16]]), QWEN_VISION_HEAD_DIM, QWEN_VISION_MERGE, QWEN_VISION_ROPE_THETA)
    out["rope"] = rope_table(cos, sin)
    qscale = torch.ones(3 * QWEN_VISION_HIDDEN, dtype=torch.float32)
    qscale[:QWEN_VISION_HIDDEN] = ATT_SCALE
    blocks = []
    for i in range(QWEN_VISION_DEPTH):
        p = f"blocks.{i}."
        wq, xq = _ln_fold(f(p + "attn.qkv.weight").t(), f(p + "attn.qkv.bias"), f(p + "norm1.weight"), f(p + "norm1.bias"), qscale, wdtype)
        w1, x1 = _ln_fold(f(p + "mlp.linear_fc1.weight").t(), f(p + "mlp.linear_fc1.bias"), f(p + "norm2.weight"), f(p + "norm2.bias"), None, wdtype)
        blocks.append({
            "qkv": wq, "qkv_x": xq,
            "proj": f(p + "attn.proj.weight").t().to(wdtype), "proj_x": _ext(f(p + "attn.proj.bias")),
            "fc1": w1, "fc1_x": x1,
            "fc2": f(p + "mlp.linear_fc2.weight").t().to(wdtype), "fc2_x": _ext(f(p + "mlp.linear_fc2.bias")),
        })
    out["blocks"] = blocks
    mergers = []
    for name, post in [(f"deepstack_merger_list.{d}.", True) for d in range(3)] + [("merger.", False)]:
        g, beta = f(name + "norm.weight"), f(name + "norm.bias")
        if not post:
            g, beta = g.repeat(4), beta.repeat(4)
        w1t, b1 = f(name + "linear_fc1.weight").t(), f(name + "linear_fc1.bias")
        wf = (g[:, None] * w1t).to(wdtype)
        mergers.append({
            "post": post,
            "fc1": wf, "fc1_x": _ext(beta @ w1t + b1),
            "fc2": f(name + "linear_fc2.weight").t().to(wdtype), "fc2_x": _ext(f(name + "linear_fc2.bias")),
        })
    out["mergers"] = mergers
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


def block_stream(b: Dict, col: G.Column, fc1p: bool = False, tiles: Optional[Tuple[torch.Tensor, ...]] = None) -> torch.Tensor:
    q, pr, f1, f2 = tiles if tiles is not None else block_tiles(b)
    parts = [q[:, u * G.HD_T:(u + 1) * G.HD_T] for u in range(col.h0, col.h0 + col.nh)]
    parts.append(pr[:, col.n0:col.n0 + col.nx])
    step = 1 if fc1p else G.FB
    for fb in range(col.f0, col.f0 + col.nf, step):
        parts.append(f1[:, fb:min(fb + step, col.f0 + col.nf)])
    parts.append(f2[:, col.n0:col.n0 + col.nx])
    return _pad(parts, col.block_tiles)


def mrg_tiles(m: Dict) -> Tuple[torch.Tensor, ...]:
    return _tg(m["fc1"], m["fc1_x"]), _tg(m["fc2"], m["fc2_x"])


def mrg_stream(m: Dict, col: G.Column, tiles: Optional[Tuple[torch.Tensor, ...]] = None) -> torch.Tensor:
    f1, f2 = tiles if tiles is not None else mrg_tiles(m)
    parts = []
    for fb in range(col.f0, col.f0 + col.nf, G.MFB):
        parts.append(f1[:, fb:min(fb + G.MFB, col.f0 + col.nf)])
    parts.append(f2[:, col.m0:col.m0 + col.nm])
    return _pad(parts, col.mrg_tiles)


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


def block_arena(b: Dict, g: G.Geometry, fc1p: bool = False) -> torch.Tensor:
    t = block_tiles(b)
    return arena([block_stream(b, c, fc1p, t) for c in g.cols])


def mrg_arena(m: Dict, g: G.Geometry) -> torch.Tensor:
    t = mrg_tiles(m)
    return arena([mrg_stream(m, c, t) for c in g.cols])


def const_tiles(cams: int = 2) -> torch.Tensor:
    t = torch.zeros(G.N_CONST, TILE, TILE)
    t[G.C_ONES] = 1.0
    t[G.C_IDENT] = torch.eye(TILE)
    t[G.C_E0][:, 0] = 1.0
    for q in range(4):
        t[G.C_L0 + q][:, 8 * q:8 * q + 8] = 1.0
        t[G.C_B0 + q][8 * q, :] = 1.0 / 1024.0
    t[G.C_DM][0, 0] = -1.0
    t[G.C_DS][0, 1] = 1.0
    t[G.C_G4] = torch.block_diag(*[torch.full((4, 4), 0.25)] * 8)
    if cams == 1:
        for p in range(4):
            for q in range(4):
                for tt in range(8):
                    t[G.C_SEL + p * 4 + q][8 * q + tt, 4 * tt + p] = 1.0
        return tilize(t.to(torch.bfloat16))
    for p in range(4):
        for h in range(2):
            for i in range(2):
                a = t[G.C_SEL + (p * 2 + h) * 2 + i]
                for m in range(16 * h, 16 * h + 16):
                    r = 4 * m + p - 64 * h - 32 * i
                    if 0 <= r < TILE:
                        a[m, r] = 1.0
    return tilize(t.to(torch.bfloat16))
