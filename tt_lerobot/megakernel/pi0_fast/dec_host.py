# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host weight arena packing, RoPE table, causal masks, and FAST vocabulary LM head for Stage 3 (FAST_DECODE)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from . import dec_geometry as D
from .pe_host import MASK_NEG, PI0FastWeights

T = 32


def _w_tiles(w: torch.Tensor) -> torch.Tensor:
    """``[K, N]`` -> ``[Kt, Nt, 32, 32]``."""
    k, n = w.shape
    return w.reshape(k // T, T, n // T, T).permute(0, 2, 1, 3)


def build_decode_layer_arenas(pp: PI0FastWeights, layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ONE Gemma-2B layer into 8-bank direct-streaming arenas ``(w16 [8, 640, 32, 32], w8 [8, 12800, 32, 32])``.

    Per-layer arenas keep peak host RAM under 0.5 GB (vs 15 GB monolithic) and upload ~10x faster.
    """
    plan = D.plan_decode_banks()
    a16 = torch.zeros(D.N_BANKS, plan.tiles16_per_bank, T, T, dtype=torch.bfloat16)
    a8 = torch.zeros(D.N_BANKS, plan.tiles8_per_bank, T, T, dtype=torch.float32)

    vp = pp.vlm[layer]
    tq = _w_tiles(vp.wqkv).to(torch.bfloat16)  # [64, 80, 32, 32]
    to = _w_tiles(vp.wo)  # [64, 64, 32, 32]
    tu = _w_tiles(vp.wug)  # [64, 1024, 32, 32]
    td = _w_tiles(vp.wd)  # [512, 64, 32, 32]

    # 1. QKV pair cores (0..9, 0..3)
    for x in range(10):
        for y in range(4):
            xy = (x, y)
            if x < 8:
                c0, c1 = x * 8 + y, x * 8 + y + 4
            elif x == 8:
                c0, c1 = 64 + y, 64 + y + 4
            else:
                c0, c1 = 72 + y, 72 + y + 4
            b = plan.bank16[xy]
            p = plan.off16[xy] // D.T16
            a16[b, p : p + 128] = tq[:, [c0, c1]].reshape(128, T, T)

    # 2. Main cores (0..7, 0..7): O_proj (64), Gate|Up (1024), Down (512)
    for x in range(8):
        for y in range(8):
            xy = (x, y)
            b = plan.bank8[xy]
            p = plan.off8[xy] // D.T8
            m = x * 8 + y
            a8[b, p : p + 64] = to[:, m]
            p += 64
            h0 = y * 64 + x * 8
            for j in range(8):
                h = h0 + j
                a8[b, p : p + 128] = tu[:, [h, D.MLP_T + h]].reshape(128, T, T)
                p += 128
            k0 = y * 64
            n0 = x * 8
            for k_out in range(8):
                a8[b, p : p + 64] = td[k0 : k0 + 64, n0 + k_out]
                p += 64

    return a16, a8


def decode_rope_table(
    max_pos: int = 1280, head_dim: int = 256, base: float = 10000.0, bf16_inv_freq: bool = True
) -> torch.Tensor:
    """``[max_pos, 1024]`` bf16 ROW_MAJOR: each row ``pos`` = ``[cosq(256) | sinq(256) | cosk(256) | sink(256)]``."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    if bf16_inv_freq:
        # Matches LeRobot PI0FastPaliGemma.to_bfloat16_for_selected_params() which casts rotary_emb.inv_freq to bf16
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
    return torch.cat(tiles, dim=1).contiguous()  # [32, 1024] -> 32 tiles along width!


def decode_consts() -> torch.Tensor:
    """``[32, 96]`` TILE_LAYOUT bf16: ``[ONES, IDENT, ZERO]``."""
    return torch.cat([torch.ones(T, T), torch.eye(T), torch.zeros(T, T)], dim=1).contiguous()


class FastVocabLMHead:
    """Exact fp32 host ``lm_head`` over the FAST + Action prefix + stop vocabulary (~0.10 ms/token) OR full 257K vocab.

    Folds ``final_g = 1 + model.language_model.norm.weight`` into ``lm_head`` in fp32 so the megakernel outputs
    unscaled ``x * rsqrt(mean(x^2) + eps)`` directly.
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
            # Keep bf16 for full vocab RAM efficiency, apply final_g to hidden vector
            self.weight_full = lm_head_bf16
            self.weight_fast = None
        else:
            # Cover all FAST action tokens [vocab_size - 1 - skip - (action_vocab_size-1) .. vocab_size - 1 - skip]
            # plus all prefix/control/stop tokens ("Action", ":", "▁", "|", EOS, BOS, PAD, "\n", etc.)
            hi = vocab_size - fast_skip_tokens  # exclusive: 257024
            lo = max(0, hi - action_vocab_size)  # 254976 (covers BOTH 1024- and 2048-vocab FAST tokenizers!)
            ids = sorted(set(special_token_ids) | set(range(lo, hi)))
            self.token_ids = torch.tensor(ids, dtype=torch.long)
            # Fold final_g in fp32 into the compact [~2056, 2048] projection matrix (~16 MB -> fits L3 cache!)
            w_sub = lm_head_bf16[self.token_ids].float()
            self.weight_fast = (w_sub * self.final_g[None, :]).contiguous()
            self.weight_full = None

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
