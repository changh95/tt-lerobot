# SPDX-License-Identifier: Apache-2.0
"""GR00T-N1.7 Stage 1 (GR00T_VISION) 8-bank bfp8 weight arena packer + LN-fold + constant tiles."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..config import (
    GR00TN17LayoutSpec,
    LAYOUT_DROID,
    N_IMAGES,
    PREFIX_VISION,
    VIS_HEAD_DIM,
    VIS_HIDDEN,
    VIS_LAYERS,
    VIS_MERGE,
    VIS_POS_GRID,
    VIS_ROPE_THETA,
    VIS_TEMPORAL_PATCH,
    VIT_GRID_THW,
)
from ..preprocess import fold_temporal_patch_weight, signed_rope_table, vision_pos_embeds, vision_rope_tables
from . import geometry as G

TILE = 32
ATT_SCALE = VIS_HEAD_DIM**-0.5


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
) -> Tuple[torch.Tensor, torch.Tensor]:
    wt, b, g, beta = wt.float(), b.float(), g.float(), beta.float()
    wf = g[:, None] * wt
    bias = beta @ wt + b
    if col_scale is not None:
        wf = wf * col_scale[None]
        bias = bias * col_scale
    wq = _round_bfp8(wf)
    return wf.to(torch.bfloat16), _ext(wq.sum(0), bias)


def fold_vision(
    rd: Callable[[str], torch.Tensor],
    prefix: str = PREFIX_VISION,
    *,
    layout_spec: GR00TN17LayoutSpec = LAYOUT_DROID,
) -> Dict:
    f = lambda n: rd(prefix + n).float()
    out: Dict = {}
    pw = f("patch_embed.proj.weight")
    out["patch"] = fold_temporal_patch_weight(pw, VIS_TEMPORAL_PATCH).t().contiguous().to(torch.bfloat16)
    pos = vision_pos_embeds(
        f("pos_embed.weight"), (layout_spec.vit_grid_thw,) * layout_spec.n_images, VIS_POS_GRID, VIS_MERGE
    )
    out["posb"] = (pos + f("patch_embed.proj.bias")[None]).float().contiguous()
    cos, sin = vision_rope_tables((layout_spec.vit_grid_thw,), VIS_HEAD_DIM, VIS_MERGE, VIS_ROPE_THETA)
    out["rope"] = signed_rope_table(cos, sin).contiguous()

    qscale = torch.ones(3 * VIS_HIDDEN, dtype=torch.float32)
    qscale[:VIS_HIDDEN] = ATT_SCALE
    blocks = []
    block_lns = []
    for i in range(VIS_LAYERS):
        p = f"blocks.{i}."
        wq_raw = f(p + "attn.qkv.weight").t() * qscale[None]
        bq_raw = f(p + "attn.qkv.bias") * qscale
        blocks.append(
            {
                "qkv": wq_raw.to(torch.bfloat16),
                "qkv_x": _ext(bq_raw),
                "proj": f(p + "attn.proj.weight").t().to(torch.bfloat16),
                "proj_x": _ext(f(p + "attn.proj.bias")),
                "fc1": f(p + "mlp.linear_fc1.weight").t().to(torch.bfloat16),
                "fc1_x": _ext(f(p + "mlp.linear_fc1.bias")),
                "fc2": f(p + "mlp.linear_fc2.weight").t().to(torch.bfloat16),
                "fc2_x": _ext(f(p + "mlp.linear_fc2.bias")),
            }
        )
        block_lns.append(
            (
                f(p + "norm1.weight"),
                f(p + "norm1.bias"),
                f(p + "norm2.weight"),
                f(p + "norm2.bias"),
            )
        )
    out["blocks"] = blocks
    out["block_lns"] = block_lns
    mergers = []
    for name, post in [(f"deepstack_merger_list.{d}.", True) for d in range(3)] + [("merger.", False)]:
        g, beta = f(name + "norm.weight"), f(name + "norm.bias")
        if not post:
            g, beta = g.repeat(4), beta.repeat(4)
        w1t, b1 = f(name + "linear_fc1.weight").t(), f(name + "linear_fc1.bias")
        mergers.append(
            {
                "post": post,
                "fc1": (g[:, None] * w1t).to(torch.bfloat16),
                "fc1_x": _ext(beta @ w1t + b1),
                "fc2": f(name + "linear_fc2.weight").t().to(torch.bfloat16),
                "fc2_x": _ext(f(name + "linear_fc2.bias")),
            }
        )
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
    # TRISC consumes col j outer, k inner! (ct=1, rt=6)
    t = _tg(w["patch"])  # [PE_T, D_T, 32, 32]
    parts = [t[:, col.n0 + j] for j in range(col.nx)]
    return _pad(parts, col.patch_tiles)


def block_tiles(b: Dict) -> Tuple[torch.Tensor, ...]:
    return (
        _tg(b["qkv"], b["qkv_x"]),
        _tg(b["proj"], b["proj_x"]),
        _tg(b["fc1"], b["fc1_x"]),
        _tg(b["fc2"]),
        _tg(b["fc2_x"]),
    )


def block_stream(b: Dict, col: G.Column, tiles: Optional[Tuple[torch.Tensor, ...]] = None) -> torch.Tensor:
    # Exact TRISC consumption order:
    #   1. QKV: for u in [h0, h0+nh): for c in 0..1: k=0..32 (D_T+1)
    #   2. PROJ: for j in [n0, n0+nx): k=0..32 (D_T+1)
    #   3. For fc in 0..3:
    #        FC1: for fi in [fc0, fc0+nfc): k=0..32 (D_T+1)
    #        FC2: for j in [n0, n0+nx): k=fc*32..(fc+1)*32-1 [+ bias tile on fc==3!]
    q, pr, f1, f2, f2x = tiles if tiles is not None else block_tiles(b)
    parts: List[torch.Tensor] = []
    for u in range(col.h0, col.h0 + col.nh):
        for c in range(G.HD_T):
            parts.append(q[:, u * G.HD_T + c])
    for u in range(col.v0, col.v0 + col.nv):
        for c in range(G.HD_T):
            parts.append(q[:, u * G.HD_T + c])
    for j in range(col.nx):
        parts.append(pr[:, col.n0 + j])
    for fc in range(G.F_CHUNKS):
        base_f = fc * G.F_CHUNK
        for fi in range(col.nfc):
            parts.append(f1[:, base_f + col.fc0 + fi])
        for j in range(col.nx):
            parts.append(f2[base_f : base_f + G.F_CHUNK, col.n0 + j])
            if fc + 1 == G.F_CHUNKS:
                parts.append(f2x[0:1, col.n0 + j])
    return _pad(parts, col.block_tiles)


def mrg_tiles(m: Dict) -> Tuple[torch.Tensor, ...]:
    return _tg(m["fc1"], m["fc1_x"]), _tg(m["fc2"], m["fc2_x"])


def mrg_stream(m: Dict, col: G.Column, tiles: Optional[Tuple[torch.Tensor, ...]] = None) -> torch.Tensor:
    # Merger FC1: pairs of 2 cols (k-major within each 2-col block for mm_ct<2>!)
    # Merger FC2: pairs of 2 cols (k-major within each 2-col block for mm_ct<2>!)
    f1, f2 = tiles if tiles is not None else mrg_tiles(m)
    parts: List[torch.Tensor] = []
    for fi in range(col.mf0, col.mf0 + col.mnf, 2):
        parts.append(f1[:, fi : min(fi + 2, col.mf0 + col.mnf)])
    for j in range(col.m0, col.m0 + col.nm, 2):
        parts.append(f2[:, j : min(j + 2, col.m0 + col.nm)])
    return _pad(parts, col.mrg_tiles)


def arena(streams: Sequence[torch.Tensor]) -> torch.Tensor:
    """Page-striped ``[8, T_bank, 32, 32]`` across all 8 Blackhole DRAM banks."""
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


def mrg_arena(m: Dict, g: G.Geometry) -> torch.Tensor:
    t = mrg_tiles(m)
    return arena([mrg_stream(m, c, t) for c in g.cols])


def block_ln_table(block_lns: Sequence[Tuple[torch.Tensor, ...]], g: G.Geometry) -> torch.Tensor:
    """Compact per-column ``[C * LN_TILES * 32, 32]`` bf16 BroadcastType::ROW table for explicit block LN1 & LN2."""
    rows_per_col = G.LN_TILES * TILE  # 288 = 24 blocks * 2 LNs * 3 cols * 2 (w, b)
    out = torch.zeros(len(g.cols), rows_per_col, TILE, dtype=torch.bfloat16)
    for l, (w1, b1, w2, b2) in enumerate(block_lns):
        w1t = w1.reshape(G.D_T, TILE).to(torch.bfloat16)
        b1t = b1.reshape(G.D_T, TILE).to(torch.bfloat16)
        w2t = w2.reshape(G.D_T, TILE).to(torch.bfloat16)
        b2t = b2.reshape(G.D_T, TILE).to(torch.bfloat16)
        for col in g.cols:
            for j in range(col.nx):
                base0 = ((l * 2 + 0) * G.NX_MAX + j) * 2
                base1 = ((l * 2 + 1) * G.NX_MAX + j) * 2
                out[col.x, base0 + 0] = w1t[col.n0 + j]
                out[col.x, base0 + 1] = b1t[col.n0 + j]
                out[col.x, base1 + 0] = w2t[col.n0 + j]
                out[col.x, base1 + 1] = b2t[col.n0 + j]
    return out.reshape(len(g.cols) * rows_per_col, TILE).contiguous()


def const_tiles(defs: Optional[Dict[str, int]] = None) -> torch.Tensor:
    d = G.D if defs is None else defs
    t = torch.zeros(d["N_CONST"], TILE, TILE, dtype=torch.float32)
    t[d["C_ONES"]] = 1.0
    t[d["C_IDENT"]] = torch.eye(TILE)
    t[d["C_E0"]][:, 0] = 1.0
    t[d["C_DM"]][0, 0] = -1.0
    t[d["C_DS"]][0, 1] = 1.0
    t[d["C_G4"]] = torch.block_diag(*[torch.full((4, 4), 0.25)] * 8)
    for q in range(2 * d["RB"]):
        t[d["C_L0"] + q][:, q] = 1.0
        t[d["C_B0"] + q][q, :] = 1.0 / float(VIS_HIDDEN)
    for p in range(4):
        for m in range(8):
            t[d["C_SEL"] + p][m, 4 * m + p] = 1.0
    t[d["C_ZERO"]] = 0.0
    return tilize(t.to(torch.bfloat16))
