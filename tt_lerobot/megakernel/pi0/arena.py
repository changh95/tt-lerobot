# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Step-invariant DRAM weight arenas for the pi0 expert megakernel (Stage 3: PI0_EXPERT).

Because pi0 uses standard GemmaRMSNorm (shift=0, gates=1), ALL 18-layer expert weights are step-invariant:
  - ``w8``    (bfp8, 1 shared tensor, ~90 MB): folded qkv + folded up|gate across all 18 layers.
  - ``w16``   (bf16, 1 shared tensor, ~92 MB): o_proj + down across all 18 layers, PLUS H0's step-invariant
    ``W_fused_in (4p) + W_at2 (128p) + W_out' (4p) + b_out (1p)``.
  - ``h0_wc`` (bf16, 1 compact tensor for up to 16 steps): H0's per-step ``[b_fused_in[s] (4p), side (16p)]``
    where ``side[m] = [b_at2[2m], W_state[2m], b_state[2m], b_at2[2m+1], W_state[2m+1], b_state[2m+1], 0, 0]``.
"""

from __future__ import annotations

from typing import Tuple

import torch

from ..common import dram_bank_striped_memory_config
from . import geometry as G
from .host_model import PI0ExpertParams

T = G.TILE


def w_tiles(w: torch.Tensor) -> torch.Tensor:
    k, n = w.shape
    return w.reshape(k // T, T, n // T, T).permute(0, 2, 1, 3)


def row_bcast_tiles(v: torch.Tensor) -> torch.Tensor:
    return v.reshape(-1, 1, T).expand(-1, T, T)


def qkv_share(tq: torch.Tensor, c0: int, c1: int) -> torch.Tensor:
    # [32 K, 2 col, 32, 32] -> 8 pages x (4 K x 2 col) interleaved for ROW_MOP ct=2, k_steps=4
    return tq[:, [c0, c1]].contiguous().reshape(-1, T, T)


def ug_share(tu: torch.Tensor, j0: int, j1: int) -> torch.Tensor:
    # Per j: [32 K, 2 (up, gate), 32, 32] -> 8 pages x (4 K x 2 col) interleaved for ROW_MOP ct=2, k_steps=4
    out = [tu[:, [j, G.MLP_T + j]].contiguous().reshape(-1, T, T) for j in (j0, j1)]
    return torch.cat(out, 0)


def wo_share(to: torch.Tensor, n: int) -> torch.Tensor:
    # [64 K, 32, 32] -> 8 pages x 8 K for ROW_MOP ct=1, k_steps=8
    return to[:, n].contiguous()


def wd_share(td: torch.Tensor, kg: int, ng: int) -> torch.Tensor:
    # [16 K, 4 col, 32, 32] -> 8 pages x (2 K x 4 col) interleaved for ROW_MOP ct=4, k_steps=2
    return td[kg * 16 : (kg + 1) * 16, 4 * ng : 4 * ng + 4].contiguous().reshape(-1, T, T)


class PI0ArenaBuilder:
    """Packs the single shared step-invariant ``(w8, w16)`` arena pair, ``h0_wc``, and ``owner_side``."""

    def __init__(self, params: PI0ExpertParams, shape: G.Shape):
        self.p = params
        self.shape = shape
        self.roles = G.build_roles(shape)
        self.plan = G.plan_banks(shape)

    def build_shared(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build step-invariant ``(w8 [8, T8, 32, 32], w16 [8, T16, 32, 32])``."""
        plan = self.plan
        a8 = torch.zeros(G.N_BANKS, plan.tiles8_per_bank, T, T)
        a16 = torch.zeros(G.N_BANKS, plan.tiles16_per_bank, T, T)
        pos8 = {xy: plan.off8[xy] // G.TILE_BYTES["bfp8"] for xy in plan.bank}
        pos16 = {xy: plan.off16[xy] // G.TILE_BYTES["bf16"] for xy in plan.bank}

        def put(arena, pos, xy, tiles):
            b = plan.bank[xy]
            n = tiles.shape[0]
            arena[b, pos[xy] : pos[xy] + n] = tiles
            pos[xy] += n

        # Step-start distributed W_at2 (4 bfp8 pages per Owner core at l == 0)
        tw_at2 = w_tiles(self.p.w_at2)  # [32 Kt, 32 Nt, 32, 32]
        for xy, r in self.roles.items():
            if xy in plan.bank and r.has(G.R_OWNER):
                put(a8, pos8, xy, tw_at2[:, r.owner_n].contiguous())

        # All 18 expert layers: qkv, wo, ug, wd ALL in bfp8 (w8)!
        for l in range(G.N_LAYERS):
            tq = w_tiles(self.p.wqkv[l])
            tu = w_tiles(self.p.wug[l])
            to = w_tiles(self.p.wo[l])
            td = w_tiles(self.p.wd[l])
            for xy, r in self.roles.items():
                if xy not in plan.bank or r.has(G.R_H0):
                    continue
                if r.has(G.R_PAIR):
                    c0 = G.qkv_col(r.pair_kind, r.head, r.pair_j)
                    c1 = G.qkv_col(r.pair_kind, r.head, r.pair_j + 4)
                    put(a8, pos8, xy, qkv_share(tq, c0, c1))
                if r.has(G.R_OWNER):
                    put(a8, pos8, xy, wo_share(to, r.owner_n))
                if r.has(G.R_MLP):
                    j0, j1 = G.mlp_hcols(r.mlp_kg, r.mlp_ng)
                    put(a8, pos8, xy, ug_share(tu, j0, j1))
                    put(a8, pos8, xy, wd_share(td, r.mlp_kg, r.mlp_ng))

        # H0 step-invariant W16 stream: W_fused_in (4p) + W_out' (4p) + b_out (1p) = 9 pages
        xy = G.H0
        put(a16, pos16, xy, w_tiles(self.p.w_fused_in)[0].contiguous())  # [32, 32, 32] = 4 pages
        put(a16, pos16, xy, w_tiles(self.p.w_out)[:, 0].contiguous())  # [32, 32, 32] = 4 pages
        bout_page = torch.zeros(G.PAGE_TILES, T, T)
        bout_page[0] = row_bcast_tiles(self.p.b_out)[0]
        put(a16, pos16, xy, bout_page)  # 1 page

        for xy2 in plan.bank:
            p = plan.pages[xy2]
            assert pos8[xy2] * G.TILE_BYTES["bfp8"] - plan.off8[xy2] == p["w8"] * G.PAGE_TILES * G.TILE_BYTES["bfp8"], xy2
            assert pos16[xy2] * G.TILE_BYTES["bf16"] - plan.off16[xy2] == p["w16"] * G.PAGE_TILES * G.TILE_BYTES["bf16"], xy2

        return a8, a16

    def build_owner_side(self) -> torch.Tensor:
        """Build ``[1, 1, 32, 96*32]`` bf16 tensor of per-owner ``[W_state[n], b_state[n], b_at2[n]]`` (read once at boot)."""
        w_st_t = w_tiles(self.p.w_state)[0]  # [32, 32, 32]
        b_st_t = row_bcast_tiles(self.p.b_state)  # [32, 32, 32]
        b_at2_t = row_bcast_tiles(self.p.b_at2)  # [32, 32, 32]
        tiles = []
        for n in range(G.D_T):
            tiles.extend([w_st_t[n], b_st_t[n], b_at2_t[n]])
        return torch.cat(tiles, dim=1).reshape(1, 1, T, 3 * G.D_T * T).contiguous()

    def build_h0_wc(self, num_steps: int) -> torch.Tensor:
        """Build ``h0_wc [8, N_STEPS * H0_WC_PAGES * 8, 32, 32]`` bf16 host tensor for ``num_steps`` Euler steps."""
        assert 1 <= num_steps <= G.N_STEPS
        h0_bank = self.plan.bank[G.H0]
        step_tiles = G.H0_WC_PAGES * G.PAGE_TILES
        awc = torch.zeros(G.N_BANKS, G.N_STEPS * step_tiles, T, T)

        b_fused_list = self.p.b_fused_for_steps(num_steps)
        for s in range(num_steps):
            base = s * step_tiles
            awc[h0_bank, base : base + 32] = row_bcast_tiles(b_fused_list[s])
        return awc


def to_device_layout(arena: torch.Tensor) -> torch.Tensor:
    nb, t, th, tw = arena.shape
    return arena.permute(1, 2, 0, 3).contiguous().reshape(t * th, nb * tw)


def memory_config(n_tiles_per_bank: int):
    return dram_bank_striped_memory_config(n_tiles_per_bank)


def upload_shared_arenas(builder: PI0ArenaBuilder, device, num_steps: int = 10):
    """Upload step-invariant ``(w8, w16)``, per-step ``h0_wc``, and boot-once ``owner_side`` to Blackhole DRAM."""
    import ttnn

    a8, a16 = builder.build_shared()
    w8 = ttnn.from_torch(
        to_device_layout(a8),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config(a8.shape[1]),
    )
    del a8
    w16 = ttnn.from_torch(
        to_device_layout(a16).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config(a16.shape[1]),
    )
    del a16
    awc = builder.build_h0_wc(num_steps)
    h0_wc = ttnn.from_torch(
        to_device_layout(awc).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config(awc.shape[1]),
    )
    del awc
    oside = builder.build_owner_side()
    owner_side = ttnn.from_torch(
        oside.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    del oside
    return w8, w16, h0_wc, owner_side
