# SPDX-License-Identifier: Apache-2.0
"""Host weight folding and 8-bank arena packing for GR00T-N1.7 Stage 2B (GR00T_ADAPTER)."""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..config import DIT_HEAD_DIM, DIT_HEAD_DIM_PAD, DIT_HEADS, PREFIX_DIT, PREFIX_VLLN, PREFIX_VLSA, VLSA_HEAD_DIM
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


def bias_tiles(b: torch.Tensor) -> torch.Tensor:
    """Row-0 bias tile [N/32, 32, 32] (consumed via C_E0 @ W_bias)."""
    n = b.numel() // TILE
    t = torch.zeros(n, TILE, TILE, dtype=torch.bfloat16)
    t[:, 0, :] = b.float().reshape(n, TILE).to(torch.bfloat16)
    return t


def _round_bfp8(w: torch.Tensor) -> torch.Tensor:
    k, n = w.shape
    t = w.float().reshape(k // 16, 16, n // 16, 16).permute(0, 2, 1, 3)
    amax = t.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0
    exp = torch.where(nz, torch.floor(torch.log2(torch.where(nz, amax, torch.ones_like(amax)))), torch.zeros_like(amax))
    step = torch.ldexp(torch.ones_like(exp), (exp - 6).to(torch.int32))
    q = torch.where(nz, torch.round(t / step).clamp(-127.0, 127.0) * step, torch.zeros_like(t))
    return q.permute(0, 2, 1, 3).reshape(k, n)


def fold_ln_linear(w_out_in: torch.Tensor, b_out: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold affine LN(gamma, beta) into Linear(W, b):
      y = rstd * [ x @ (gamma[:,None]*W^T) + (-mu) * sum_i(gamma_i W^T[i,:]) + std * (beta @ W^T + b) ].
    Returns ``(W_folded [K/32, N/32, 32, 32], ext_tiles [N/32, 32, 32])`` in bf16.
    """
    wt = w_out_in.float().t()  # [K, N]
    wf = gamma.float()[:, None] * wt
    col0 = _round_bfp8(wf).sum(dim=0)  # [N] exact quantized colsum!
    col1 = beta.float() @ wt + b_out.float()  # [N]
    n_t = wt.shape[1] // TILE
    ext = torch.zeros(n_t, TILE, TILE, dtype=torch.bfloat16)
    ext[:, 0, :] = col0.reshape(n_t, TILE).to(torch.bfloat16)
    ext[:, 1, :] = col1.reshape(n_t, TILE).to(torch.bfloat16)
    return tile_grid(wf.to(torch.bfloat16)), ext


def _pad_dit_kv(w_out_in: torch.Tensor, b_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad DiT cross K/V out-axis per head from 48 -> 64 ([1536, 2048] -> [2048, 2048])."""
    extra = DIT_HEAD_DIM_PAD - DIT_HEAD_DIM
    w = F.pad(w_out_in.float().reshape(DIT_HEADS, DIT_HEAD_DIM, -1), (0, 0, 0, extra)).reshape(DIT_HEADS * DIT_HEAD_DIM_PAD, -1)
    b = F.pad(b_out.float().reshape(DIT_HEADS, DIT_HEAD_DIM), (0, extra)).reshape(DIT_HEADS * DIT_HEAD_DIM_PAD)
    return w, b


def extract_adapter_weights(rd: Callable[[str], torch.Tensor]) -> Dict:
    """Extract vlln, 4 VL-SA blocks, 8 Image Cross-KV blocks, and 8 Text Cross-KV blocks."""
    vlln = {
        "w": rd(PREFIX_VLLN + "weight").float(),
        "b": rd(PREFIX_VLLN + "bias").float(),
    }
    vlsa_blocks = []
    scale = float(VLSA_HEAD_DIM) ** -0.5
    for i in range(G.N_BLOCKS):
        p = f"{PREFIX_VLSA}transformer_blocks.{i}."
        wq = rd(p + "attn1.to_q.weight").float() * scale
        bq = rd(p + "attn1.to_q.bias").float() * scale
        wk = rd(p + "attn1.to_k.weight").float()
        bk = rd(p + "attn1.to_k.bias").float()
        wv = rd(p + "attn1.to_v.weight").float()
        bv = rd(p + "attn1.to_v.bias").float()
        vlsa_blocks.append(
            {
                "ln1_w": rd(p + "norm1.weight").float(),
                "ln1_b": rd(p + "norm1.bias").float(),
                "qkv_w": torch.cat([wq, wk, wv], dim=0),
                "qkv_b": torch.cat([bq, bk, bv], dim=0),
                "wo": rd(p + "attn1.to_out.0.weight").float(),
                "bo": rd(p + "attn1.to_out.0.bias").float(),
                "ln3_w": rd(p + "norm3.weight").float(),
                "ln3_b": rd(p + "norm3.bias").float(),
                "ff1_w": rd(p + "ff.net.0.proj.weight").float(),
                "ff1_b": rd(p + "ff.net.0.proj.bias").float(),
                "ff2_w": rd(p + "ff.net.2.weight").float(),
                "ff2_b": rd(p + "ff.net.2.bias").float(),
            }
        )
    img_kv = []
    txt_kv = []
    for blk in range(0, 32, 2):
        p = f"{PREFIX_DIT}transformer_blocks.{blk}.attn1."
        wk, bk = _pad_dit_kv(rd(p + "to_k.weight"), rd(p + "to_k.bias"))
        wv, bv = _pad_dit_kv(rd(p + "to_v.weight"), rd(p + "to_v.bias"))
        entry = {
            "blk": blk,
            "wkv": torch.cat([wk, wv], dim=0),  # [4096, 2048]
            "bkv": torch.cat([bk, bv], dim=0),  # [4096]
        }
        if blk % 4 == 0:
            txt_kv.append(entry)
        else:
            img_kv.append(entry)
    assert len(txt_kv) == G.N_TXT_CROSS and len(img_kv) == G.N_IMG_CROSS
    return {"vlln": vlln, "blocks": vlsa_blocks, "img_kv": img_kv, "txt_kv": txt_kv}


def _pair_stream_bias(w_grid: torch.Tensor, b_t: Optional[torch.Tensor], c0: int, nc: int) -> List[torch.Tensor]:
    """Emit [K, nc] in pairs (ct=2 + 2 bias/ext) + optional odd col (ct=1 + 1 bias/ext + 1 zero pad -> always even!)."""
    parts: List[torch.Tensor] = []
    z1 = torch.zeros(1, TILE, TILE, dtype=torch.bfloat16)
    j = 0
    while j < nc:
        nb = 2 if (nc - j >= 2) else 1
        parts.append(w_grid[:, c0 + j : c0 + j + nb].reshape(-1, TILE, TILE))
        if b_t is not None:
            parts.append(b_t[c0 + j : c0 + j + nb])
            if nb == 1:
                parts.append(z1)
        j += nb
    return parts


def _pack_arena(streams: Sequence[torch.Tensor]) -> torch.Tensor:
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


def block_arena(blk: Dict[str, torch.Tensor], g: G.Geometry) -> torch.Tensor:
    wqkv, eqkv = fold_ln_linear(blk["qkv_w"], blk["qkv_b"], blk["ln1_w"], blk["ln1_b"])
    wo = tile_grid(blk["wo"].t().to(torch.bfloat16))
    bo = bias_tiles(blk["bo"])
    wff1, eff1 = fold_ln_linear(blk["ff1_w"], blk["ff1_b"], blk["ln3_w"], blk["ln3_b"])
    wff2 = tile_grid(blk["ff2_w"].t().to(torch.bfloat16))
    bff2 = bias_tiles(blk["ff2_b"])

    streams: List[torch.Tensor] = []
    for col in g.cols:
        parts: List[torch.Tensor] = []
        # 1. QKV (nh head units of HD_T=2 cols each)
        for u in range(col.h0, col.h0 + col.nh):
            c0 = u * G.HD_T
            parts.append(wqkv[:, c0 : c0 + G.HD_T].reshape(-1, TILE, TILE))
            parts.append(eqkv[c0 : c0 + G.HD_T])
        # 2. O_proj
        parts.extend(_pair_stream_bias(wo, bo, col.n0, col.nx))
        # 3. 2 chunks of FF1 -> FF2
        for fc in range(G.F_CHUNKS):
            f_off = fc * G.F_CHUNK
            parts.extend(_pair_stream_bias(wff1, eff1, f_off + col.fc0, col.nfc))
            w2_c = wff2[f_off : f_off + G.F_CHUNK]
            parts.extend(_pair_stream_bias(w2_c, bff2 if (fc + 1 == G.F_CHUNKS) else None, col.n0, col.nx))
        x = torch.cat(parts, dim=0)
        assert x.shape[0] == col.block_tiles(), (col.x, x.shape[0], col.block_tiles())
        if col.bpad:
            x = torch.cat([x, torch.zeros(col.bpad, TILE, TILE, dtype=torch.bfloat16)], dim=0)
        streams.append(x)
    return _pack_arena(streams)


def kv_arena(entry: Dict[str, torch.Tensor], g: G.Geometry) -> torch.Tensor:
    wkv = tile_grid(entry["wkv"].t().to(torch.bfloat16))
    bkv = bias_tiles(entry["bkv"])
    streams: List[torch.Tensor] = []
    for col in g.cols:
        parts = _pair_stream_bias(wkv, bkv, col.kv0, col.nkv)
        x = torch.cat(parts, dim=0)
        assert x.shape[0] == col.kv_tiles(), (col.x, x.shape[0], col.kv_tiles())
        if col.kpad:
            x = torch.cat([x, torch.zeros(col.kpad, TILE, TILE, dtype=torch.bfloat16)], dim=0)
        streams.append(x)
    return _pack_arena(streams)


def vlln_table(vlln: Dict[str, torch.Tensor]) -> torch.Tensor:
    """``[128, 1024]`` fp32 tiles: row-broadcast vlln.weight[0..63] | vlln.bias[64..127]."""
    rb = lambda v: v.float().reshape(-1, 1, TILE).expand(-1, TILE, TILE).contiguous()
    return tilize(torch.cat([rb(vlln["w"]), rb(vlln["b"])], dim=0))


def const_tiles() -> torch.Tensor:
    t = torch.zeros(G.N_CONST, TILE, TILE, dtype=torch.float32)
    t[G.C_ONES] = 1.0
    t[G.C_IDENT] = torch.eye(TILE)
    t[G.C_E0, :, 0] = 1.0
    t[G.C_DM, 0, 0] = -1.0
    t[G.C_DS, 0, 1] = 1.0
    for q in range(4):
        t[G.C_L0 + q, :, q] = 1.0
        t[G.C_B0 + q, q, :] = 1.0 / 2048.0
    t[G.C_ZERO] = 0.0
    return tilize(t.to(torch.bfloat16))
