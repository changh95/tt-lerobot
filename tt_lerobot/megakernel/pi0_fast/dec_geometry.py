# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host geometry mirror of ``kernels_dec/dec_defs.hpp`` for Stage 3 (FAST_DECODE)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from tt_lerobot.megakernel.common import resolve_dispatch_profile

KDIR_DEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_dec")
DEC_DEFS_PATH = os.path.join(KDIR_DEC, "dec_defs.hpp")


def parse_dec_defs(path: str = DEC_DEFS_PATH, ncol: int = 11) -> Dict[str, int]:
    if ncol not in (11, 12):
        raise ValueError(f"FAST_DECODE runs on 11 or 12 columns, not {ncol}")
    out: Dict[str, int] = {}
    lit = re.compile(r"^\s*constexpr\s+uint32_t\s+([A-Z_0-9]+)\s*=\s*([0-9]+)\s*;")
    tern = re.compile(r"^\s*constexpr\s+uint32_t\s+([A-Z_0-9]+)\s*=\s*NCOL\s*==\s*11\s*\?\s*([0-9]+)\s*:\s*([0-9]+)\s*;")
    with open(path) as f:
        for line in f:
            m, t = lit.match(line), tern.match(line)
            if re.match(r"^\s*constexpr\s+uint32_t\s+NCOL\s*=\s*DEC_NCOL\s*;", line):
                name, val = "NCOL", ncol
            elif m:
                name, val = m.group(1), int(m.group(2))
            elif t:
                name, val = t.group(1), int(t.group(2) if ncol == 11 else t.group(3))
            else:
                continue
            if name in out:
                raise ValueError(f"dec_defs.hpp defines {name} twice")
            out[name] = val
    return out


_, _, _DEFAULT_NCOL = resolve_dispatch_profile()
DD = parse_dec_defs(ncol=_DEFAULT_NCOL)
globals().update(DD)

TILE = 32
TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "fp32": 4096, "raw": 1024}


@dataclass(frozen=True)
class CBSpec:
    cb_id: int
    fmt: str
    pages: int
    fp32_unpack: bool = False

    @property
    def page_bytes(self) -> int:
        return TILE_BYTES[self.fmt]

    @property
    def total_bytes(self) -> int:
        return self.pages * self.page_bytes


def dec_cb_table() -> List[CBSpec]:
    return [
        CBSpec(CB_IN0, "bf16", 64),  # noqa: F821
        CBSpec(CB_HG, "bf16", 64),  # noqa: F821
        CBSpec(CB_W16, "bf16", 64),  # noqa: F821
        CBSpec(CB_W8, "bfp8", 64),  # noqa: F821
        CBSpec(CB_ROPE, "bf16", 4),  # noqa: F821
        CBSpec(CB_QKVO, "bf16", 2),  # noqa: F821
        CBSpec(CB_Q, "bf16", 8),  # noqa: F821
        CBSpec(CB_KV8, "bfp8", 2 * MAX_PRE_PER_CH * DH_T),  # noqa: F821
        CBSpec(CB_KV16, "bf16", 2 * MAX_DEC_PASS * DH_T),  # noqa: F821
        CBSpec(CB_MSK, "bf16", MAX_PRE_PER_CH),  # noqa: F821
        CBSpec(CB_SS, "bf16", MAX_PRE_PER_CH),  # noqa: F821
        CBSpec(CB_M, "bf16", 1),  # noqa: F821
        CBSpec(CB_OP, "bf16", 16),  # noqa: F821
        CBSpec(CB_MLOC, "bf16", 2),  # noqa: F821
        CBSpec(CB_LLOC, "fp32", 2, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_PART, "bf16", N_ATTN_CH * DH_T),  # noqa: F821
        CBSpec(CB_PM, "bf16", N_ATTN_CH),  # noqa: F821
        CBSpec(CB_PL, "fp32", N_ATTN_CH, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_SPILL, "fp32", N_ATTN_CH, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_D, "fp32", N_ATTN_CH, fp32_unpack=False),  # noqa: F821
        CBSpec(CB_CTXO, "bf16", DH_T),  # noqa: F821
        CBSpec(CB_XRES, "fp32", 2, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_XS, "bf16", 2),  # noqa: F821
        CBSpec(CB_R, "fp32", 1, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_SCR, "fp32", 2, fp32_unpack=False),  # noqa: F821
        CBSpec(CB_S_OUT, "fp32", 1, fp32_unpack=False),  # noqa: F821
        CBSpec(CB_SUM, "fp32", 8, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_H, "bf16", 8),  # noqa: F821
        CBSpec(CB_DP, "fp32", 2, fp32_unpack=False),  # noqa: F821
        CBSpec(CB_RED, "fp32", 8, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_CONST, "bf16", N_CONSTS),  # noqa: F821
        CBSpec(CB_SYNC, "raw", 1),  # noqa: F821
        CBSpec(CB_EMB, "bf16", 1),  # noqa: F821
        CBSpec(CB_M2, "bf16", 1),  # noqa: F821
    ]


def dec_l1_bytes() -> int:
    return sum(c.total_bytes for c in dec_cb_table())


def core_role(x: int, y: int, ncol: int = NCOL) -> int:  # noqa: F821
    hub_x = 10 if ncol == 11 else 11
    bits = 0
    if x < 8 and y < 8:
        bits |= DR_MAIN  # noqa: F821
    if x < 10 and y < 4:
        bits |= DR_PAIR  # noqa: F821
    if x < 8 and y < N_ATTN_CH:  # noqa: F821
        bits |= DR_UNIT  # noqa: F821
    if x < 8 and y == 0:
        bits |= DR_MERGER  # noqa: F821
    if x == 0 and y < N_ATTN_CH:  # noqa: F821
        bits |= DR_KVLEAD  # noqa: F821
    if x == 0 and y < 8:
        bits |= DR_ROWLEAD  # noqa: F821
    if x == hub_x and y == HUB_Y:  # noqa: F821
        bits |= DR_HUB  # noqa: F821
    return bits


@dataclass
class BankPlan:
    bank16: Dict[Tuple[int, int], int]
    off16: Dict[Tuple[int, int], int]
    tiles16_per_bank: int
    bank8: Dict[Tuple[int, int], int]
    off8: Dict[Tuple[int, int], int]
    tiles8_per_bank: int


def plan_decode_banks() -> BankPlan:
    """Perfectly balanced 8-bank per-layer striping for 40 QKV pair cores (5/bank) and 64 main cores (8/bank)."""
    # Per layer: QKV = 128 bf16 tiles per pair core -> 5 cores * 128 = 640 tiles/bank/layer
    tiles_qkv_core = 128
    bank16: Dict[Tuple[int, int], int] = {}
    off16: Dict[Tuple[int, int], int] = {}
    pos16 = [0] * N_BANKS  # noqa: F821
    for x in range(10):
        for y in range(4):
            b = (x * 4 + y) % N_BANKS  # noqa: F821
            bank16[(x, y)] = b
            off16[(x, y)] = pos16[b] * T16  # noqa: F821
            pos16[b] += tiles_qkv_core
    assert len(set(pos16)) == 1, pos16  # 640 tiles per bank per layer

    # Per layer: O (64) + Gate|Up (1024) + Down (512) = 1600 bfp8 tiles/core -> 8 cores * 1600 = 12,800 tiles/bank/layer
    tiles_w8_core = 64 + 1024 + 512
    bank8: Dict[Tuple[int, int], int] = {}
    off8: Dict[Tuple[int, int], int] = {}
    pos8 = [0] * N_BANKS  # noqa: F821
    for x in range(8):
        for y in range(8):
            b = (x + y) % N_BANKS  # noqa: F821
            bank8[(x, y)] = b
            off8[(x, y)] = pos8[b] * T8  # noqa: F821
            pos8[b] += tiles_w8_core
    assert len(set(pos8)) == 1, pos8  # 12,800 tiles per bank per layer

    return BankPlan(
        bank16=bank16,
        off16=off16,
        tiles16_per_bank=pos16[0],
        bank8=bank8,
        off8=off8,
        tiles8_per_bank=pos8[0],
    )
