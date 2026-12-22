# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compiled presets for ``pi0_fast`` modular persistent Blackhole megakernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from tt_lerobot.megakernel.common import CompiledPreset, resolve_dispatch_profile

from . import pe_geometry as P

TOKENS_PER_IMAGE = 256
CAMERAS = (1, 2, 3)
PROMPT_BUCKETS = (32, 64, 128, 224)
MAX_DECODE_STEPS = 256
MAX_DECODE_TILES = MAX_DECODE_STEPS // 32  # 8


@dataclass(frozen=True)
class PI0FastPreset:
    cameras: int
    prompt_len: int
    pshape: P.PShape
    compiled: CompiledPreset

    @property
    def key(self) -> Tuple[int, int]:
        return (self.cameras, self.prompt_len)

    @property
    def prefix_len(self) -> int:
        return TOKENS_PER_IMAGE * self.cameras + self.prompt_len

    @property
    def cache_rows(self) -> int:
        return 32 * self.pshape.ptv


def make_preset(cameras: int, prompt_len: int, *, dispatch: str | None = None) -> PI0FastPreset:
    _, _, gx = resolve_dispatch_profile(dispatch)
    name = f"c{cameras}_l{prompt_len}"
    ps = P.prefix_shape(cameras, prompt_len, name=name, ncol=gx)
    P.check_ops(ps)
    compiled = CompiledPreset(
        name=name,
        grid_x=gx,
        grid_y=10,
        num_cameras=cameras,
        prompt_bucket=prompt_len,
        action_row_bucket=1,  # 1-token autoregressive decode
        mm_fidelity=3,
        att_fidelity=3,
        extra_defines=(("PE_RUN_LAST_MLP", "1"), ("DEC_N_LAYERS", "18"), ("DEC_MAX_DECODE_TILES", str(MAX_DECODE_TILES))),
    )
    return PI0FastPreset(cameras=cameras, prompt_len=prompt_len, pshape=ps, compiled=compiled)


def presets_for(cameras: int, *, dispatch: str | None = None) -> List[PI0FastPreset]:
    if cameras not in CAMERAS:
        raise ValueError(f"pi0_fast megakernel supports cameras in {CAMERAS}, got {cameras}")
    return [make_preset(cameras, L, dispatch=dispatch) for L in PROMPT_BUCKETS]


def alloc_pshape(presets: List[PI0FastPreset]) -> P.PShape:
    return P.PShape(
        name="alloc",
        mt=max(p.pshape.mt for p in presets),
        ptv=max(p.pshape.ptv for p in presets),
        rv=max(p.pshape.rv for p in presets),
        lt=max(p.pshape.lt for p in presets),
        ntok=max(p.pshape.ntok for p in presets),
        img=max(p.pshape.img for p in presets),
        ncol=presets[0].pshape.ncol,
    )
