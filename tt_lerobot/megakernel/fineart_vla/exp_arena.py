# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-step 8-bank DRAM weight arenas for Stage 3A (FINEART_EXPERT, 4-layer packed wc, ZERO UMD at import)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from . import exp_geometry as G
from .exp_host import ExpertParams, compute_adarms_schedule, fold

T = G.TILE


def w_tiles(w: torch.Tensor) -> torch.Tensor:
    k, n = w.shape
    return w.reshape(k // T, T, n // T, T).permute(0, 2, 1, 3)


def row_bcast_tiles(v: torch.Tensor) -> torch.Tensor:
    return v.reshape(-1, 1, T).expand(-1, T, T)


def qkv_share(tq: torch.Tensor, c0: int, c1: int) -> torch.Tensor:
    return tq[:, [c0, c1]].contiguous().reshape(-1, T, T)


def ug_share(tu: torch.Tensor, j0: int, j1: int) -> torch.Tensor:
    return torch.cat([tu[:, [j, G.MLP_T + j]].contiguous().reshape(-1, T, T) for j in (j0, j1)], 0)


def wo_share(to: torch.Tensor, n: int) -> torch.Tensor:
    return to[:, n].contiguous()


def wd_share(td: torch.Tensor, kg: int, ng: int) -> torch.Tensor:
    return td[kg * 16 : (kg + 1) * 16, 4 * ng : 4 * ng + 4].contiguous().reshape(-1, T, T)


def to_device_layout(arena: torch.Tensor) -> torch.Tensor:
    nb, t, th, tw = arena.shape
    return arena.permute(1, 2, 0, 3).reshape(t * th, nb * tw)


def memory_config(n_tiles_per_bank: int):
    import ttnn

    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(G.N_BANKS - 1, 0))])
    spec = ttnn.ShardSpec(grid, (n_tiles_per_bank * T, T), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)


class ArenaBuilder:
    """Host packing of per-step AdaRMS folded arenas for one shape (supports arbitrary N <= 16!)."""

    def __init__(self, params: ExpertParams, shape: G.Shape):
        self.p = params
        self.shape = shape
        self.roles = G.build_roles(shape)
        self.plan = G.plan_banks(shape)
        self.n_steps = len(params.dts)
        self._to = [w_tiles(w) for w in self.p.wo]
        self._td = [w_tiles(w) for w in self.p.wd]

    def build_steps_for(self, num_steps: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        _, mods, final = compute_adarms_schedule(self.p, num_steps)
        return [self.step(s, mods=mods, final=final) for s in range(num_steps)]

    def step(
        self,
        s: int,
        *,
        mods: Optional[List] = None,
        final: Optional[List] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mods_use = self.p.mods if mods is None else mods
        final_use = self.p.final if final is None else final
        plan = self.plan
        a8 = torch.zeros(G.N_BANKS, plan.tiles8_per_bank, T, T)
        a16 = torch.zeros(G.N_BANKS, plan.tiles16_per_bank, T, T)
        pos8 = {xy: plan.off8[xy] // G.TILE_BYTES["bfp8"] for xy in plan.bank}
        pos16 = {xy: plan.off16[xy] // G.TILE_BYTES["bf16"] for xy in plan.bank}
        posc = {xy: plan.offc[xy] // G.TILE_BYTES["bf16"] for xy in plan.bank}

        def put(arena, pos, xy, tiles):
            b = plan.bank[xy]
            n = tiles.shape[0]
            arena[b, pos[xy] : pos[xy] + n] = tiles
            pos[xy] += n

        packed_wc = {
            xy: torch.zeros(-(-G.N_LAYERS // 4), T, T)
            for xy, r in self.roles.items()
            if xy in plan.bank and not r.has(G.R_H0) and (r.has(G.R_PAIR) or r.has(G.R_MLP) or r.has(G.R_OWNER))
        }
        for l in range(G.N_LAYERS):
            si, hi, gi, sp, hp, gp = mods_use[s][l]
            wq, cq = fold(self.p.wqkv[l], si, hi)
            wu, cu = fold(self.p.wug[l], sp, hp)
            tq, cq_t = w_tiles(wq), row_bcast_tiles(cq[0])
            tu, cu_t = w_tiles(wu), row_bcast_tiles(cu[0])
            ga, gm = row_bcast_tiles(gi), row_bcast_tiles(gp)
            t_idx, r0 = l // 4, (l % 4) * 8
            for xy, r in self.roles.items():
                if xy not in plan.bank or r.has(G.R_H0):
                    continue
                pwc = packed_wc[xy]
                if r.has(G.R_PAIR):
                    c0 = G.qkv_col(r.pair_kind, r.head, r.pair_j)
                    c1 = G.qkv_col(r.pair_kind, r.head, r.pair_j + 4)
                    put(a8, pos8, xy, qkv_share(tq, c0, c1))
                    pwc[t_idx, r0 + G.WC_CQKV] = cq_t[c0][0]
                    pwc[t_idx, r0 + G.WC_CQKV + 1] = cq_t[c1][0]
                if r.has(G.R_OWNER):
                    put(a8, pos8, xy, wo_share(self._to[l], r.owner_n))
                    pwc[t_idx, r0 + G.WC_GATTN] = ga[r.owner_n][0]
                    pwc[t_idx, r0 + G.WC_GMLP] = gm[r.owner_n][0]
                if r.has(G.R_MLP):
                    j0, j1 = G.mlp_hcols(r.mlp_kg, r.mlp_ng)
                    put(a8, pos8, xy, ug_share(tu, j0, j1))
                    put(a8, pos8, xy, wd_share(self._td[l], r.mlp_kg, r.mlp_ng))
                    pwc[t_idx, r0 + G.WC_CUG + 0] = cu_t[j0][0]
                    pwc[t_idx, r0 + G.WC_CUG + 1] = cu_t[j1][0]
                    pwc[t_idx, r0 + G.WC_CUG + 2] = cu_t[G.MLP_T + j0][0]
                    pwc[t_idx, r0 + G.WC_CUG + 3] = cu_t[G.MLP_T + j1][0]

        for xy, pwc in packed_wc.items():
            put(a16, posc, xy, pwc)

        xy = G.H0
        tin = w_tiles(self.p.w_in)[0]
        bin_ = row_bcast_tiles(self.p.b_in)
        put(a16, pos16, xy, tin.contiguous())
        sf, hf = final_use[s]
        wout, cout = fold(self.p.w_out, sf, hf)
        put(a16, pos16, xy, w_tiles(wout)[:, 0].contiguous())
        page = torch.zeros(G.PAGE_TILES, T, T)
        page[0] = row_bcast_tiles(cout[0] + self.p.b_out)[0]
        put(a16, pos16, xy, page)
        put(a16, posc, xy, bin_.contiguous())

        for xy2 in plan.bank:
            p = plan.pages[xy2]
            wc_tiles = p["wc"] * G.PAGE_TILES if xy2 == G.H0 else p["wc"]
            assert pos8[xy2] * G.TILE_BYTES["bfp8"] - plan.off8[xy2] == p["w8"] * G.PAGE_TILES * G.TILE_BYTES["bfp8"]
            assert pos16[xy2] * G.TILE_BYTES["bf16"] - plan.off16[xy2] == p["w16"] * G.PAGE_TILES * G.TILE_BYTES["bf16"]
            assert posc[xy2] * G.TILE_BYTES["bf16"] - plan.offc[xy2] == wc_tiles * G.TILE_BYTES["bf16"]
        return a8, a16


def upload(builder: ArenaBuilder, device) -> Tuple[List, List]:
    import ttnn

    w8, w16 = [], []
    for s in range(builder.n_steps):
        a8, a16 = builder.step(s)
        w8.append(
            ttnn.from_torch(
                to_device_layout(a8),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=memory_config(a8.shape[1]),
            )
        )
        del a8
        w16.append(
            ttnn.from_torch(
                to_device_layout(a16).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=memory_config(a16.shape[1]),
            )
        )
        del a16
    return w8, w16
