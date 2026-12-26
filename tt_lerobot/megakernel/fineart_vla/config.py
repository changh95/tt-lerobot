# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Configuration and compiled preset geometry for the FineART-VLA persistent Blackhole megakernel (ZERO UMD)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from tt_lerobot.megakernel.common import CompiledPreset, resolve_dispatch_profile

from . import dec_geometry as D
from . import exp_geometry as G
from . import pe_geometry as P

TOKENS_PER_IMAGE = 256
CAMERAS = (1, 2, 3, 4)
DEFAULT_PROMPT_BUCKETS = (32, 64, 128)
ALL_PROMPT_BUCKETS = (32, 64, 128, 224)
SUFFIX_BUCKETS = (32, 64)

# Allocatable L1 per core with MEGAKERNEL_WORKER_L1_SIZE = 1,395,712 B (64 KiB cut)
L1_PER_CORE = 1_371_136
L1_OTHER = 12_288  # persistent L1 besides KV caches (noise, RoPE tables, out)
L1_MIN_FREE = 16_384


@dataclass(frozen=True)
class FineARTPreset:
    """Compiled geometry for one (cameras, prompt_bucket, suffix_rows) preset across all 4 persistent programs."""

    cameras: int
    prompt_len: int
    suffix_rows: int
    shape: G.Shape
    pshape: P.PShape
    dispatch_mode: str = "tensix"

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
            grid_x=self.pshape.ncol,
            grid_y=P.GRID_Y,
            num_cameras=self.cameras,
            prompt_bucket=self.prompt_len,
            action_row_bucket=self.suffix_rows,
        )

    def check(self) -> None:
        self.shape.check()
        P.check_ops(self.pshape)
        if self.pshape.ntok != self.prompt_len or self.pshape.ptv * G.TILE != self.prefix_len:
            raise AssertionError(f"preset {self.key}: prefix shape mismatch")
        if self.shape.suffix_rows != self.suffix_rows or self.prefix_keys < self.prefix_len:
            raise AssertionError(f"preset {self.key}: expert shape mismatch")
        if self.pshape.ptv > D.N_PRE_CH * D.MAX_PRE_PER_CH:
            raise AssertionError(
                f"preset {self.key}: ptv={self.pshape.ptv} > SUBTASK_DECODE max {D.N_PRE_CH * D.MAX_PRE_PER_CH}"
            )


def make_preset(
    cameras: int,
    prompt_len: int,
    suffix_rows: int,
    *,
    dispatch: Optional[str] = None,
) -> FineARTPreset:
    _, mode, ncol = resolve_dispatch_profile(dispatch)
    name = f"c{cameras}_l{prompt_len}_s{suffix_rows}"
    ps = P.prefix_shape(cameras, prompt_len, name, ncol=ncol)
    sh = G.expert_shape(name, ps.ptv, suffix_rows)
    p = FineARTPreset(cameras, prompt_len, suffix_rows, sh, ps, dispatch_mode=mode)
    p.check()
    return p


def alloc_pshape(presets: Sequence[FineARTPreset]) -> P.PShape:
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


def kv_l1_bytes(cache_rows: int, ncores: int = 110) -> int:
    pages = (cache_rows // G.TILE) * 8
    return 2 * G.N_LAYERS * -(-pages // ncores) * G.TILE_BYTES["bfp8"]


def program_cb_bytes(p: FineARTPreset, *, lm_bfp8: bool = False) -> Dict[str, int]:
    pd = P.parse_pe_defs(ncol=p.pshape.ncol)
    fixed_pe = pd["PS_WORDS"] * pd["PSTRIDE"] + 2 * P.OPD_BYTES + (P.T16 + P.T8 + P.T32 + 64)
    out: Dict[str, int] = {}
    for gi, (_, n_img) in enumerate(P.vision_groups(p.cameras)):
        ps_g = dataclasses.replace(p.pshape, img=n_img)
        out[f"vision{gi}"] = fixed_pe + max(64, P.arena_need(ps_g, (0, P.OP_EMBED)))
    out["prefix_sys1"] = fixed_pe + max(64, P.arena_need(p.pshape, (P.OP_EMBED, P.OP_SYS1_STOP)))
    out["prefix_sys2"] = fixed_pe + max(64, P.arena_need(p.pshape, (P.OP_EMBED, P.N_OPS)))
    out["expert"] = G.cb_union_bytes(p.shape)
    out["decode"] = D.dec_l1_bytes(lm_bfp8=lm_bfp8)
    return out


def kv_in_dram(presets: Sequence[FineARTPreset], *, lm_bfp8: bool = False, enable_system2: bool = True) -> bool:
    ncores = presets[0].pshape.ncol * P.GRID_Y
    rows = max(p.cache_rows for p in presets)
    persistent = L1_OTHER + kv_l1_bytes(rows, ncores=ncores)
    for p in presets:
        cbs = program_cb_bytes(p, lm_bfp8=lm_bfp8)
        if not enable_system2:
            cbs.pop("decode", None)
            cbs.pop("prefix_sys2", None)
        if L1_PER_CORE - persistent - max(cbs.values()) < L1_MIN_FREE:
            return True
    return False


@dataclass
class FineARTVLAMegakernelConfig:
    """Runtime & compilation configuration for ``FineARTVLAMegakernel``."""

    weights_repo_or_path: str = "lerobot/FineART-VLA-subtask-midtrained"
    device_id: int = 0
    dispatch: Optional[str] = None
    num_cameras: Optional[int] = None  # auto-detected from checkpoint config.json (3 for ALOHA!)
    action_horizon: Optional[int] = None  # auto-detected from chunk_size (50)
    num_inference_steps: Optional[int] = None  # auto-detected from checkpoint (10)
    prompt_buckets: Tuple[int, ...] = DEFAULT_PROMPT_BUCKETS
    enable_system1: bool = True
    enable_system2: bool = True
    lm_head_dtype: str = "bfp8"  # "bfp8" (100% exact 5/5 subtask match @ 6.10 ms/tok!) or "bf16" (7.13 ms/tok)
    kv_dram: Optional[bool] = None  # None = auto (L1 when >= 16 KiB free across all active programs)
    dec_mm_fidelity: int = 2
    dec_att_fidelity: int = 2
    suppress_loc_tokens_default: bool = True
    max_subtask_tokens: int = 32
    camera_keys: Tuple[str, ...] = field(
        default_factory=lambda: (
            "observation.images.cam_high",
            "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist",
        )
    )

    @property
    def lm_bfp8(self) -> bool:
        d = self.lm_head_dtype.strip().lower()
        if d in ("bfp8", "bfloat8", "bfloat8_b"):
            return True
        if d in ("bf16", "bfloat16"):
            return False
        raise ValueError(f"Unsupported lm_head_dtype={self.lm_head_dtype!r} (expected 'bf16' or 'bfp8')")
