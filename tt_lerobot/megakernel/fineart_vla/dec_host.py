# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host weight arena packing (18L Gemma-2B + full 257,152-vocab ct=4 lm_head), RoPE, and masks for Stage 3B (ZERO UMD)."""

from __future__ import annotations

from typing import Optional

import torch

from . import dec_geometry as D
from .pe_host import MASK_NEG
from .weights import FineARTPrefixWeights

T = 32
_FAST_ACTION_VOCAB_SIZE = 1024


def _w_tiles(w: torch.Tensor) -> torch.Tensor:
    k, n = w.shape
    return w.reshape(k // T, T, n // T, T).permute(0, 2, 1, 3)


def build_decode_layer_arena(
    pp: FineARTPrefixWeights,
    layer: int,
    ncol: int = D.NCOL,
    bcols: Optional[D.BankColumns] = None,
) -> torch.Tensor:
    """Pack ONE Gemma-2B layer into 1-column-per-bank bfp8 arena ``[8, 13440, 32, 32]`` (840 pages/bank)."""
    roles = D.build_dec_roles(ncol, bcols)
    plan = D.plan_decode_banks(ncol, bcols, lm_bfp8=False)
    a8 = torch.zeros(D.N_BANKS, plan.tiles8_per_bank, T, T, dtype=torch.bfloat16)

    vp = pp.vlm[layer]
    tq = _w_tiles(vp.wqkv).to(torch.bfloat16)
    to = _w_tiles(vp.wo).to(torch.bfloat16)
    tu = _w_tiles(vp.wug).to(torch.bfloat16)
    td = _w_tiles(vp.wd).to(torch.bfloat16)

    for xy, r in roles.items():
        if not r.has(D.DR_MAIN):
            continue
        b = plan.bank[xy]
        p = plan.off8[xy] // D.T8
        p_start = p

        if r.has(D.DR_PAIR):
            if r.pkind == D.PK_Q:
                c0, c1 = r.head * 8 + r.pj, r.head * 8 + r.pj + 4
            elif r.pkind == D.PK_K:
                c0, c1 = 64 + r.pj, 64 + r.pj + 4
            else:
                c0, c1 = 72 + r.pj, 72 + r.pj + 4
            a8[b, p : p + 128] = tq[:, [c0, c1]].reshape(128, T, T)
            p += 128

        a8[b, p : p + 64] = to[:, r.owner_m]
        p += 64

        h0 = xy[1] * D.KG_H_TILES + r.ci * 8
        for j in range(8):
            h = h0 + j
            a8[b, p : p + 128] = tu[:, [h, D.MLP_T + h]].reshape(128, T, T)
            p += 128

        k0 = xy[1] * D.KG_H_TILES
        for grp in range(2):
            n0 = r.ci * 8 + 4 * grp
            a8[b, p : p + 256] = td[k0 : k0 + D.KG_H_TILES, n0 : n0 + 4].reshape(256, T, T)
            p += 256

        assert (p - p_start) == plan.pages8[xy] * D.DPAGE_T

    return a8


def build_full_lm_head_arena(
    pp: FineARTPrefixWeights,
    *,
    ncol: int = D.NCOL,
    bcols: Optional[D.BankColumns] = None,
    lm_bfp8: bool = False,
) -> torch.Tensor:
    """Pack FULL 257,152-vocab folded ``lm_head`` ``[2048, 257152]`` into 1-col-per-bank ``[8, T_lm, 32, 32]`` bf16!

    Folds ``final_g = 1 + model.language_model.norm.weight`` into each core's vocab slice in fp32
    (streaming per core -> ZERO 2.1 GB temporary fp32 full-vocab allocation!).
    Each ct=4 group (K=64 tiles, N=4 tiles) is stored interleaved ``[64, 4, 32, 32] -> [256, 32, 32]``,
    exact match for BOTH ``lm_bfp8=True`` (16 pages x 16 bfp8 tiles) and ``lm_bfp8=False`` (32 pages x 8 bf16 tiles).
    """
    roles = D.build_dec_roles(ncol, bcols)
    plan = D.plan_decode_banks(ncol, bcols, lm_bfp8=lm_bfp8)
    lm_tb = D.T8 if lm_bfp8 else D.T16
    a_lm = torch.zeros(D.N_BANKS, plan.tiles_lm_per_bank, T, T, dtype=torch.bfloat16)

    lm_w = pp.lm_head  # [257152, 2048] bf16
    fg = pp.final_g.float()  # [2048]
    v_total = int(lm_w.shape[0])

    for xy, r in roles.items():
        if not r.has(D.DR_MAIN):
            continue
        b = plan.bank[xy]
        p = plan.off_lm[xy] // lm_tb
        v0 = r.lm_tile0 * T
        n_tok = r.lm_groups * D.LM_CT * T
        v1 = min(v0 + n_tok, v_total)

        w_sub = torch.zeros(n_tok, 2048, dtype=torch.float32)
        if v1 > v0:
            w_sub[: v1 - v0] = lm_w[v0:v1].float() * fg[None, :]
        # [n_tok, 2048] -> transpose [2048, n_tok] -> [64 Kt, lm_groups, 4 Nt, 32, 32]
        tw = w_sub.T.contiguous().reshape(64, T, r.lm_groups, D.LM_CT, T).permute(2, 0, 3, 1, 4)
        # [lm_groups, 64, 4, 32, 32] -> [lm_groups * 256, 32, 32]
        tiles = tw.contiguous().reshape(r.lm_groups * 256, T, T).to(torch.bfloat16)
        a_lm[b, p : p + tiles.shape[0]] = tiles

    return a_lm


def decode_rope_table(
    max_pos: int = 1536, head_dim: int = 256, base: float = 10000.0, bf16_inv_freq: bool = True
) -> torch.Tensor:
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    if bf16_inv_freq:
        inv = inv.to(torch.bfloat16).float()
    ang = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv)
    c, s = torch.cos(ang), torch.sin(ang)
    cos = torch.cat([c, c], dim=1)
    sin = torch.cat([-s, s], dim=1)
    return torch.cat([cos / 16.0, sin / 16.0, cos, sin], dim=1).to(torch.bfloat16).contiguous()


def causal_row_masks() -> torch.Tensor:
    tiles = []
    for r in range(T):
        v = torch.full((T,), MASK_NEG, dtype=torch.float32)
        v[: r + 1] = 0.0
        tiles.append(v.reshape(1, T).expand(T, T))
    return torch.cat(tiles, dim=1).contiguous()


def decode_consts() -> torch.Tensor:
    ones = torch.ones(T, T)
    return torch.cat([ones, ones / 2048.0, torch.eye(T), torch.zeros(T, T)], dim=1).contiguous()


class HostFullVocabLMHead:
    """Host fallback LM head for ``temperature > 0``, ``top_p < 1.0``, or ``return_hiddens=True``."""

    def __init__(self, lm_head_bf16: torch.Tensor, final_g: torch.Tensor, fast_skip_tokens: int = 128):
        self.lm_head_bf16 = lm_head_bf16  # [257152, 2048] bf16
        self.final_g = final_g.float().contiguous()
        self.vocab_size = int(lm_head_bf16.shape[0])
        self.fast_skip_tokens = int(fast_skip_tokens)

    def sample_next(
        self,
        hidden_unscaled: torch.Tensor,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        suppress_loc_tokens: bool = True,
        eos_token_id: int = 1,
        block_eos: bool = False,
    ) -> int:
        h = (hidden_unscaled.float().reshape(2048) * self.final_g).to(self.lm_head_bf16.dtype)
        logits = (self.lm_head_bf16 @ h).float()
        fast_lo = self.vocab_size - 1 - self.fast_skip_tokens - (_FAST_ACTION_VOCAB_SIZE - 1)
        if 0 < fast_lo < 256000:
            logits[fast_lo:256000] = float("-inf")
        if suppress_loc_tokens:
            logits[256000:257024] = float("-inf")
        if block_eos:
            logits[eos_token_id] = float("-inf")
        if temperature <= 0.0:
            return int(logits.argmax().item())
        probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
        if top_p < 1.0:
            sorted_p, sorted_ix = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            mask = cum > top_p
            mask[0] = False
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-8)
            choice = torch.multinomial(sorted_p, num_samples=1)
            return int(sorted_ix[choice].item())
        return int(torch.multinomial(probs, num_samples=1).item())
