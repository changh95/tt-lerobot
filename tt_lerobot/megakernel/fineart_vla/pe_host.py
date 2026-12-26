# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host bank-striped weight arenas, RoPE tables, masks, and im2col for FineART-VLA VISION & PREFIX (ZERO UMD)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from . import pe_geometry as P
from .weights import FineARTPrefixWeights, SigLayer, VlmLayer

T = 32
MASK_NEG = -30000.0


def op_pages(o: P.Op, w: torch.Tensor, ncol: int = P.NCOL) -> List[torch.Tensor]:
    nq, pc = P.mm_nq(o), o.piece
    wt = w.reshape(w.shape[0] // T, T, w.shape[1] // T, T).permute(0, 2, 1, 3)
    pages = []
    for x in range(ncol):
        p0, npr = P.mm_pair0(o, x, ncol), P.mm_pairs(o, x, ncol)
        cols = [(P.pair_col(o, p, 0), P.pair_col(o, p, 1)) for p in range(p0, p0 + npr)]
        if o.mode == P.MM_R:
            order = [(c, q) for c in cols for q in range(nq)]
        else:
            grp = P.mm_s_grp(o.rpb)
            order = [(c, q0 + dq) for q0 in range(0, nq, grp) for c in cols for dq in range(grp)]
        for (c0, c1), q in order:
            ks = slice(q * pc, (q + 1) * pc)
            pg = torch.stack([wt[ks, c0], wt[ks, c1]], dim=1)
            pages.append(pg.reshape(2 * pc, T, T))
    assert len(pages) == P.op_pages_total(o)
    return pages


def stripe(ops_w: Sequence[Tuple[P.Op, torch.Tensor]], ps: P.PShape, tile_bytes: int) -> torch.Tensor:
    o_last = ops_w[-1][0]
    bank_bytes = P.mm_arena_off(o_last, ps) + P.op_bank_bytes(o_last)
    assert bank_bytes % tile_bytes == 0
    arena = torch.zeros(P.N_BANKS, bank_bytes // tile_bytes, T, T)
    for o, w in ops_w:
        off = P.mm_arena_off(o, ps)
        pb = P.mm_page_bytes(o)
        assert off % tile_bytes == 0 and pb % tile_bytes == 0 and P.mm_wtile(o) == tile_bytes
        for g, pg in enumerate(op_pages(o, w, ps.ncol)):
            t0 = (off + (g // P.N_BANKS) * pb) // tile_bytes
            arena[g % P.N_BANKS, t0 : t0 + pg.shape[0]] = pg
    return arena


def sig_layer_arena(sp: SigLayer, layer: int, ps: P.PShape) -> torch.Tensor:
    base = P.OP_S0 + layer * P.OPS_PER_LAYER
    ops = [
        (P.describe(base + 1, ps), sp.wqkv),
        (P.describe(base + 3, ps), sp.wo),
        (P.describe(base + 5, ps), sp.wfc1),
        (P.describe(base + 6, ps), sp.wfc2),
    ]
    return stripe(ops, ps, P.T8)


def vlm_layer_arena(vp: VlmLayer, layer: int, ps: P.PShape) -> torch.Tensor:
    base = P.OP_V0 + layer * P.OPS_PER_LAYER
    ops = [
        (P.describe(base + 3, ps), vp.wo),
        (P.describe(base + 5, ps), vp.wug),
        (P.describe(base + 6, ps), vp.wd),
    ]
    return stripe(ops, ps, P.T8)


def vlm_qkv_arena(vp: VlmLayer, layer: int, ps: P.PShape) -> torch.Tensor:
    return stripe([(P.describe(P.OP_V0 + layer * P.OPS_PER_LAYER + 1, ps), vp.wqkv)], ps, P.T16)


def patch_arena(pp: FineARTPrefixWeights, ps: P.PShape) -> torch.Tensor:
    return stripe([(P.describe(0, ps), pp.patch_w)], ps, P.T16)


def proj_arena(pp: FineARTPrefixWeights, ps: P.PShape) -> torch.Tensor:
    return stripe([(P.describe(P.OP_PROJ, ps), pp.proj_w)], ps, P.T8)


def rowb(v: torch.Tensor) -> torch.Tensor:
    return v.reshape(1, -1).expand(T, -1).contiguous()


def svec(pp: FineARTPrefixWeights) -> torch.Tensor:
    rows = []
    for s in pp.sig:
        v = torch.cat([s.ln1w, s.ln1b, s.bqkv, s.bo, s.ln2w, s.ln2b, s.bfc1, s.bfc2])
        assert v.numel() == P.SV_N * T
        rows.append(v)
    return rowb(torch.cat(rows))


def vvec(pp: FineARTPrefixWeights) -> torch.Tensor:
    return rowb(torch.cat([torch.cat([v.g1, v.g2]) for v in pp.vlm]))


def gvec(pp: FineARTPrefixWeights) -> torch.Tensor:
    v = torch.cat([pp.post_w, pp.post_b, pp.proj_b])
    assert v.numel() == P.GV_N * T
    return rowb(v)


def consts() -> torch.Tensor:
    ones = torch.ones(T, T)
    return torch.cat([ones, ones / 2048.0, ones / 1152.0, torch.eye(T), torch.zeros(T, T)], dim=1)


def rope_tables(
    ps: P.PShape, head_dim: int = 256, base: float = 10000.0, bf16_inv_freq: bool = True
) -> Dict[str, torch.Tensor]:
    """VLM prefix RoPE tables (bf16 inv_freq matches FineARTVLAPolicy rotary_emb.inv_freq dtype)."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    if bf16_inv_freq:
        inv = inv.to(torch.bfloat16).float()
    ang = torch.outer(torch.arange(ps.mt * T, dtype=torch.float32), inv)
    c, s = torch.cos(ang), torch.sin(ang)
    cos = torch.cat([c, c], 1)
    sin = torch.cat([-s, s], 1)
    return {"cosq": cos / 16.0, "sinq": sin / 16.0, "cosk": cos, "sink": sin}


def prefix_valid_mask(num_cameras: int, lang_masks: torch.Tensor) -> torch.Tensor:
    lm = lang_masks.reshape(1, -1).bool()
    img_v = torch.ones((1, num_cameras * 256), dtype=torch.bool)
    return torch.cat([img_v, lm], dim=1)


def vlm_key_mask(valid: torch.Tensor, ps: P.PShape) -> torch.Tensor:
    v = valid.reshape(-1).bool()
    assert v.numel() == ps.ptv * T
    return rowb(torch.where(v, 0.0, MASK_NEG).float())


def im2col_patches(images: torch.Tensor, patch: int = 14, pad_to: int = 608) -> torch.Tensor:
    b, c, h, w = images.shape
    ph, pw = h // patch, w // patch
    x = images.reshape(b, c, ph, patch, pw, patch).permute(0, 2, 4, 3, 5, 1).reshape(b, ph * pw, patch * patch * c)
    if pad_to > x.shape[-1]:
        x = torch.nn.functional.pad(x, (0, pad_to - x.shape[-1]))
    return x.contiguous()
