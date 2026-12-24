# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host weight arena packing, RoPE table, causal masks, and FAST vocabulary LM head for Stage 3 (FAST_DECODE) v3."""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from . import dec_geometry as D
from .pe_host import MASK_NEG, PI0FastWeights

T = 32


def _w_tiles(w: torch.Tensor) -> torch.Tensor:
    """``[K, N]`` -> ``[Kt, Nt, 32, 32]``."""
    k, n = w.shape
    return w.reshape(k // T, T, n // T, T).permute(0, 2, 1, 3)


def build_decode_layer_arena(
    pp: PI0FastWeights, layer: int, ncol: int = D.NCOL, bcols: Optional[D.BankColumns] = None
) -> torch.Tensor:
    """Pack ONE Gemma-2B layer into a 1-column-per-bank bfp8 arena ``[8, 13440, 32, 32]`` (840 pages/bank).

    Per-core order matches ``dec_trisc.cpp`` exactly:
      1. If ``DR_PAIR`` (y=0..4): QKV (8p = 128 tiles, interleaved [k, 2 col] for ROW_MOP ct=2, k_steps=8)
      2. O_proj         (y=0..7): O   (4p =  64 tiles, [64 K] for ROW_MOP ct=1, k_steps=16)
      3. Gate|Up        (y=0..7): UG  (64p = 1024 tiles, 8 h-tiles x [k, (up, gate)] for ROW_MOP ct=2, k_steps=8)
      4. Down           (y=0..7): Dn  (32p =  512 tiles, 2 groups x [64 K, 4 N] interleaved for ROW_MOP ct=4, k_steps=4)
    """
    roles = D.build_dec_roles(ncol, bcols)
    plan = D.plan_decode_banks(ncol, bcols)
    a8 = torch.zeros(D.N_BANKS, plan.tiles8_per_bank, T, T, dtype=torch.float32)

    vp = pp.vlm[layer]
    tq = _w_tiles(vp.wqkv)  # [64, 80, 32, 32]
    to = _w_tiles(vp.wo)    # [64, 64, 32, 32]
    tu = _w_tiles(vp.wug)   # [64, 1024, 32, 32]
    td = _w_tiles(vp.wd)    # [512, 64, 32, 32]

    for xy, r in roles.items():
        if not r.has(D.DR_MAIN):
            continue
        b = plan.bank[xy]
        p = plan.off8[xy] // D.T8
        p_start = p

        # 1. QKV (8 pages = 128 tiles)
        if r.has(D.DR_PAIR):
            if r.pkind == D.PK_Q:
                c0, c1 = r.head * 8 + r.pj, r.head * 8 + r.pj + 4
            elif r.pkind == D.PK_K:
                c0, c1 = 64 + r.pj, 64 + r.pj + 4
            else:
                c0, c1 = 72 + r.pj, 72 + r.pj + 4
            a8[b, p : p + 128] = tq[:, [c0, c1]].reshape(128, T, T)
            p += 128

        # 2. O_proj (4 pages = 64 tiles)
        a8[b, p : p + 64] = to[:, r.owner_m]
        p += 64

        # 3. Gate|Up (64 pages = 1024 tiles): row y owns h = y*64 + ci*8 + 0..7
        h0 = xy[1] * D.KG_H_TILES + r.ci * 8
        for j in range(8):
            h = h0 + j
            a8[b, p : p + 128] = tu[:, [h, D.MLP_T + h]].reshape(128, T, T)
            p += 128

        # 4. Down (32 pages = 512 tiles): 2 groups of ct=4 targeting owners ci*8 + 0..7 (SAME COLUMN!)
        k0 = xy[1] * D.KG_H_TILES
        for grp in range(2):
            n0 = r.ci * 8 + 4 * grp
            # [64 K, 4 N, 32, 32] -> 16 pages of (4 K x 4 N = 16 tiles) for ROW_MOP ct=4, k_steps=4!
            a8[b, p : p + 256] = td[k0 : k0 + D.KG_H_TILES, n0 : n0 + 4].reshape(256, T, T)
            p += 256

        assert (p - p_start) == plan.pages8[xy] * D.DPAGE_T, (xy, p - p_start, plan.pages8[xy])

    return a8


def build_lm_head_arena(
    lm_head: "FastVocabLMHead", ncol: int = D.NCOL, bcols: Optional[D.BankColumns] = None
) -> torch.Tensor:
    """Pack folded FAST ``lm_head`` ``[2048, 2080]`` into 1-column-per-bank ``bf16`` arena ``[8, 576, 32, 32]``."""
    roles = D.build_dec_roles(ncol, bcols)
    plan = D.plan_decode_banks(ncol, bcols)
    a16 = torch.zeros(D.N_BANKS, plan.tiles16_per_bank, T, T, dtype=torch.bfloat16)

    if lm_head.weight_fast is None:
        return a16

    n_fast = int(lm_head.weight_fast.shape[0])
    assert n_fast <= D.MAX_FAST_VOCAB_PAD, f"n_fast={n_fast} > {D.MAX_FAST_VOCAB_PAD}"
    w_pad = torch.zeros(2048, D.MAX_FAST_VOCAB_PAD, dtype=torch.float32)
    w_pad[:, :n_fast] = lm_head.weight_fast.T
    tw = _w_tiles(w_pad).to(torch.bfloat16)  # [64 Kt, 65 Nt, 32, 32]

    for xy, r in roles.items():
        if not r.has(D.DR_MAIN):
            continue
        b = plan.bank[xy]
        p = plan.off16[xy] // D.T16
        for t in range(r.lm_tiles):
            a16[b, p : p + 64] = tw[:, r.owner_m + t]
            p += 64

    return a16


def fast_vocab_id_table(lm_head: "FastVocabLMHead") -> torch.Tensor:
    """``[1, 2080]`` int32 ROW_MAJOR lookup table mapping fast-vocab index -> PaliGemma token ID."""
    out = torch.zeros(1, D.MAX_FAST_VOCAB_PAD, dtype=torch.int32)
    if lm_head.token_ids is not None:
        n = int(lm_head.token_ids.numel())
        out[0, :n] = lm_head.token_ids.to(torch.int32)
    return out


def decode_rope_table(
    max_pos: int = 1280, head_dim: int = 256, base: float = 10000.0, bf16_inv_freq: bool = True
) -> torch.Tensor:
    """``[max_pos, 1024]`` bf16 ROW_MAJOR: each row ``pos`` = ``[cosq(256) | sinq(256) | cosk(256) | sink(256)]``."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    if bf16_inv_freq:
        inv = inv.to(torch.bfloat16).float()
    ang = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv)
    c, s = torch.cos(ang), torch.sin(ang)
    cos = torch.cat([c, c], dim=1)
    sin = torch.cat([-s, s], dim=1)
    return torch.cat([cos / 16.0, sin / 16.0, cos, sin], dim=1).to(torch.bfloat16).contiguous()


def causal_row_masks() -> torch.Tensor:
    """``[32, 32 * 32]`` TILE_LAYOUT bf16: tile ``r`` (0..31) has 0.0 in cols ``0..r``, ``MASK_NEG`` in ``r+1..31``."""
    tiles = []
    for r in range(T):
        v = torch.full((T,), MASK_NEG, dtype=torch.float32)
        v[: r + 1] = 0.0
        tiles.append(v.reshape(1, T).expand(T, T))
    return torch.cat(tiles, dim=1).contiguous()


def decode_consts() -> torch.Tensor:
    """``[32, 128]`` TILE_LAYOUT bf16: ``[ONES, ONES/2048, IDENT, ZERO]``."""
    ones = torch.ones(T, T)
    return torch.cat([ones, ones / 2048.0, torch.eye(T), torch.zeros(T, T)], dim=1).contiguous()


class FastVocabLMHead:
    """Exact fp32 host ``lm_head`` over the FAST + Action prefix + stop vocabulary OR full 257K vocab.

    Folds ``final_g = 1 + model.language_model.norm.weight`` into ``lm_head`` in fp32.
    """

    def __init__(
        self,
        lm_head_bf16: torch.Tensor,
        final_g: torch.Tensor,
        *,
        vocab_size: int = 257152,
        fast_skip_tokens: int = 128,
        action_vocab_size: int = 2048,
        special_token_ids: Sequence[int] = (0, 1, 2, 108, 4022, 235248, 235292, 235371),
        full_vocab: bool = False,
    ):
        self.full_vocab = bool(full_vocab)
        self.final_g = final_g.float().contiguous()
        if self.full_vocab:
            self.token_ids = None
            self.weight_full = lm_head_bf16
            self.weight_fast = None
            self.n_fast_vocab = 0
        else:
            hi = vocab_size - fast_skip_tokens
            lo = max(0, hi - action_vocab_size)
            ids = sorted(set(special_token_ids) | set(range(lo, hi)))
            self.token_ids = torch.tensor(ids, dtype=torch.long)
            w_sub = lm_head_bf16[self.token_ids].float()
            self.weight_fast = (w_sub * self.final_g[None, :]).contiguous()
            self.weight_full = None
            self.n_fast_vocab = int(self.token_ids.numel())

    def project_argmax(self, hidden_unscaled: torch.Tensor, temperature: float = 0.0) -> int:
        h = hidden_unscaled.float().reshape(2048)
        if self.full_vocab:
            logits = self.weight_full.float() @ (h * self.final_g)
            if temperature > 0.0:
                probs = torch.softmax(logits / temperature, dim=-1)
                return int(torch.multinomial(probs, 1).item())
            return int(logits.argmax().item())
        logits = self.weight_fast @ h
        if temperature > 0.0:
            probs = torch.softmax(logits / temperature, dim=-1)
            idx = int(torch.multinomial(probs, 1).item())
        else:
            idx = int(logits.argmax().item())
        return int(self.token_ids[idx].item())
