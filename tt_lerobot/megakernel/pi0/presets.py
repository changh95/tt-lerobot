# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compiled presets for the pi0 persistent megakernel: (cameras, prompt_bucket, suffix_bucket) -> Preset."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..common import CompiledPreset
from . import geometry as G
from . import pe_geometry as P

TOKENS_PER_IMAGE = 256


@dataclass(frozen=True)
class Preset:
    cameras: int
    prompt_len: int  # prompt bucket L in {32, 64, 128, 224}
    suffix_rows: int  # suffix bucket S in {32, 64} (row 0 = state, rows 1..H = actions)
    shape: G.Shape
    pshape: P.PShape

    @property
    def name(self) -> str:
        return f"c{self.cameras}_l{self.prompt_len}_s{self.suffix_rows}"

    @property
    def key(self) -> Tuple[int, int, int]:
        return (self.cameras, self.prompt_len, self.suffix_rows)

    @property
    def prefix_len(self) -> int:
        return TOKENS_PER_IMAGE * self.cameras + self.prompt_len

    @property
    def prefix_keys(self) -> int:
        return self.shape.prefix_len

    @property
    def cache_rows(self) -> int:
        return G.TILE * max(-(-self.pshape.mt // 4) * 4, self.shape.nkt)

    def to_compiled_preset(self) -> CompiledPreset:
        return CompiledPreset(
            name=self.name,
            grid_x=P.NCOL,
            grid_y=P.GRID_Y,
            num_cameras=self.cameras,
            prompt_bucket=self.prompt_len,
            action_row_bucket=self.suffix_rows,
            mm_fidelity=3,
            att_fidelity=3,
        )

    def check(self) -> None:
        self.shape.check()
        G.check_roles(self.shape)
        P.check_ops(self.pshape)
        if self.pshape.ntok != self.prompt_len or self.pshape.ptv * G.TILE != self.prefix_len:
            raise AssertionError(f"preset {self.key}: prefix shape {self.pshape} does not match")
        if self.shape.suffix_rows != self.suffix_rows or self.prefix_keys < self.prefix_len:
            raise AssertionError(f"preset {self.key}: expert shape {self.shape} does not match")


def make_preset(cameras: int, prompt_len: int, suffix_rows: int) -> Preset:
    name = f"c{cameras}_l{prompt_len}_s{suffix_rows}"
    ps = P.prefix_shape(cameras, prompt_len, name)
    return Preset(cameras, prompt_len, suffix_rows, G.expert_shape(name, ps.ptv, suffix_rows), ps)


CAMERAS = (1, 2, 3, 4)
PROMPT_BUCKETS = (32, 64, 128, 224)
SUFFIX_BUCKETS = (32, 64)
PRESETS: Dict[Tuple[int, int, int], Preset] = {
    p.key: p for p in (make_preset(c, l, s) for c in CAMERAS for l in PROMPT_BUCKETS for s in SUFFIX_BUCKETS)
}
for _p in PRESETS.values():
    _p.check()


def presets_for(cameras: int, suffix_rows: int) -> List[Preset]:
    return sorted(
        (p for p in PRESETS.values() if p.cameras == cameras and p.suffix_rows == suffix_rows),
        key=lambda p: p.prompt_len,
    )


def alloc_pshape(presets: List[Preset]) -> P.PShape:
    return P.PShape(
        "alloc",
        mt=max(p.pshape.mt for p in presets),
        ptv=max(p.pshape.ptv for p in presets),
        rv=max(p.pshape.rv for p in presets),
        lt=max(p.pshape.lt for p in presets),
        ntok=max(p.pshape.ntok for p in presets),
        img=max(p.pshape.img for p in presets),
    )


L1_PER_CORE = 1_371_136
L1_OTHER = 16_384  # noise, state_in, 4 RoPE tables, out
L1_MIN_FREE = 16_384
L1_BANKS = P.NCORES


def kv_l1_bytes(cache_rows: int) -> int:
    pages = cache_rows // G.TILE * 8
    return 2 * G.N_LAYERS * -(-pages // L1_BANKS) * G.TILE_BYTES["bfp8"]


def program_cb_bytes(p: Preset) -> Dict[str, int]:
    p1 = [(c.cb_id, c.page_bytes) for c in G.cb_table(p.shape)]
    p1_arena = sum(pb for i, pb in p1 if i != G.CB_SYNC)
    fixed = P.PSYNC_BYTES + 2 * P.OPD_BYTES + (P.T16 + P.T8 + P.T32 + 64) + sum(pb for i, pb in p1 if i == G.CB_SYNC)
    out = {}
    progs = [
        (f"vision{i}", dataclasses.replace(p.pshape, img=n), (0, P.OP_EMBED))
        for i, (_, n) in enumerate(P.vision_groups(p.cameras))
    ] + [("prefix", p.pshape, (P.OP_EMBED, P.N_OPS))]
    for name, ps, ops in progs:
        out[name] = fixed + p1_arena + max(64, P.arena_need(ps, ops) - p1_arena)
    out["expert"] = G.cb_union_bytes(p.shape)
    return out


def l1_free(presets: List[Preset], kv_in_l1: bool) -> Dict[Tuple[int, int, int], int]:
    rows = max(p.cache_rows for p in presets)
    persistent = L1_OTHER + (kv_l1_bytes(rows) if kv_in_l1 else 0)
    return {p.key: L1_PER_CORE - persistent - max(program_cb_bytes(p).values()) for p in presets}


def kv_in_dram(presets: List[Preset]) -> bool:
    return min(l1_free(presets, kv_in_l1=True).values()) < L1_MIN_FREE


RING_MODE = os.environ.get("PI05_EXPERT_RINGS", "auto")
RING2_MAX_L = int(os.environ.get("PI05_EXPERT_RING2_MAX_L", "128"))
RING2_CLASS = {"prompt_len": tuple(l for l in (32, 64, 128) if l <= RING2_MAX_L), "suffix_rows": (32,)}


def _with_rings(p: Preset, layers: int) -> Preset:
    return dataclasses.replace(p, shape=dataclasses.replace(p.shape, ring_layers=layers))


def _choose_rings() -> None:
    for c in CAMERAS:
        for s in SUFFIX_BUCKETS:
            group = presets_for(c, s)
            kv_l1 = not kv_in_dram(group)
            for p in group:
                if p.prompt_len not in RING2_CLASS["prompt_len"] or s not in RING2_CLASS["suffix_rows"]:
                    continue
                trial = [_with_rings(q, 2) if q.key == p.key else q for q in group]
                if l1_free(trial, kv_l1)[p.key] >= L1_MIN_FREE:
                    PRESETS[p.key] = _with_rings(p, 2)
                    group = trial


if RING_MODE == "auto":
    _choose_rings()
