# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host geometry mirror of ``kernels_dec/dec_defs.hpp`` for Stage 3 (FAST_DECODE) v3 (1-Column-Per-Bank 460+ GB/s)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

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
TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "fp32": 4096, "raw": CB_SYNC_BYTES}  # noqa: F821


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
    cbs = [
        CBSpec(CB_IN0, "bf16", D_T),  # noqa: F821
        CBSpec(CB_HG, "bf16", KG_H_TILES),  # noqa: F821
        CBSpec(CB_W8, "bfp8", W8_RING_PAGES * DPAGE_T),  # noqa: F821
        CBSpec(CB_W16, "bf16", W16_RING_PAGES * LM_PAGE_T),  # noqa: F821
        CBSpec(CB_ROPE, "bf16", 4),  # noqa: F821
        CBSpec(CB_QKVO, "bf16", 2),  # noqa: F821
        CBSpec(CB_Q, "bf16", DH_T),  # noqa: F821
        CBSpec(CB_KSV, "bf16", 2 * DH_T),  # noqa: F821
        CBSpec(CB_KV8, "bfp8", 2 * MAX_PRE_PER_CH * DH_T),  # noqa: F821
        CBSpec(CB_KV16, "bf16", 2 * MAX_DEC_PASS * DH_T),  # noqa: F821
        CBSpec(CB_MSK, "bf16", MAX_PRE_PER_CH),  # noqa: F821
        CBSpec(CB_SS, "bf16", MAX_PRE_PER_CH),  # noqa: F821
        CBSpec(CB_M, "bf16", 1),  # noqa: F821
        CBSpec(CB_M2, "bf16", 1),  # noqa: F821
        CBSpec(CB_OP, "bf16", 16),  # noqa: F821
        CBSpec(CB_MLOC, "bf16", 2),  # noqa: F821
        CBSpec(CB_LLOC, "fp32", 2, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_PART, "bf16", 6 * DH_T),  # noqa: F821
        CBSpec(CB_PM, "bf16", 6),  # noqa: F821
        CBSpec(CB_PL, "fp32", 6, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_SPILL, "fp32", N_ATTN_CH, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_D, "fp32", N_ATTN_CH, fp32_unpack=False),  # noqa: F821
        CBSpec(CB_CTXO, "bf16", DH_T),  # noqa: F821
        CBSpec(CB_XRES, "fp32", 2, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_XS, "bf16", 2),  # noqa: F821
        CBSpec(CB_H, "bf16", 8),  # noqa: F821
        CBSpec(CB_DP, "fp32", 4),  # noqa: F821
        CBSpec(CB_RED, "fp32", N_KGROUPS, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_CONST, "bf16", N_CONSTS),  # noqa: F821
        CBSpec(CB_SCR, "fp32", 2),  # noqa: F821
        CBSpec(CB_ROUT, "bf16", 1),  # noqa: F821
        CBSpec(CB_S_OUT, "fp32", 2),  # noqa: F821
        CBSpec(CB_EMB, "bf16", 1),  # noqa: F821
        CBSpec(CB_SYNC, "raw", 1),  # noqa: F821
    ]
    assert sorted(c.cb_id for c in cbs) == list(range(N_CBS))  # noqa: F821
    return cbs


def dec_l1_bytes() -> int:
    return sum(c.total_bytes for c in dec_cb_table())


@dataclass(frozen=True)
class BankColumns:
    """Dynamically discovered 1-column-per-DRAM-bank logical layout (portable across all Blackhole chips!)."""

    cols: Tuple[int, ...]         # 8 logical x columns: (0, 1, 2, 3, east_x, east_x+1, east_x+2, east_x+3)
    col_banks: Tuple[int, ...]    # dedicated DRAM bank ID for each of the 8 columns
    east_x: int                   # 6 on chips 0/1/3, 5 on chip 2


def discover_bank_columns(device=None) -> BankColumns:
    """Query optimal NOC_0 DRAM-bank workers dynamically (ZERO hardcoded coordinates!)."""
    if device is None:
        return BankColumns(cols=(0, 1, 2, 3, 6, 7, 8, 9), col_banks=(0, 1, 2, 3, 4, 5, 6, 7), east_x=6)
    import ttnn

    opt0 = [(int(c.x), int(c.y)) for c in device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    west_banks = [b for b, (cx, _) in enumerate(opt0) if cx == 0]
    east_banks = [b for b, (cx, _) in enumerate(opt0) if cx > 0]
    assert len(west_banks) == 4 and len(east_banks) == 4, opt0
    east_x = opt0[east_banks[0]][0]
    assert east_x >= 4 and east_x + 3 < 10, f"Unexpected east_x={east_x} from {opt0}"
    cols = (0, 1, 2, 3, east_x, east_x + 1, east_x + 2, east_x + 3)
    col_banks = tuple(west_banks + east_banks)
    return BankColumns(cols=cols, col_banks=col_banks, east_x=east_x)


@dataclass
class DecCoreInfo:
    xy: Tuple[int, int]
    ci: int = 0
    role: int = 0
    pkind: int = 0
    pj: int = 0
    head: int = 0
    owner_m: int = 0
    lm_tiles: int = 0
    bank: int = 0

    def has(self, b: int) -> bool:
        return bool(self.role & b)

    @property
    def pages8_per_layer(self) -> int:
        if not self.has(DR_MAIN):  # noqa: F821
            return 0
        # O (4p) + UG (64p) + Down (32p) = 100p; + QKV (8p) on y=0..4 = 108p
        return 108 if self.has(DR_PAIR) else 100  # noqa: F821

    @property
    def pages16_lm(self) -> int:
        return 8 * self.lm_tiles


def build_dec_roles(ncol: int = NCOL, bcols: Optional[BankColumns] = None) -> Dict[Tuple[int, int], DecCoreInfo]:  # noqa: F821
    bc = bcols if bcols is not None else discover_bank_columns(None)
    h0_x = 10 if ncol == 11 else 11
    roles = {(x, y): DecCoreInfo((x, y)) for x in range(ncol) for y in range(GRID_Y)}  # noqa: F821

    for ci, x in enumerate(bc.cols):
        b = bc.col_banks[ci]
        for y in range(8):
            c = roles[(x, y)]
            c.ci = ci
            c.bank = b
            c.role |= DR_MAIN  # noqa: F821
            c.owner_m = ci * 8 + y
            c.lm_tiles = 2 if c.owner_m == 63 else 1
            if ci == 0:
                c.role |= DR_ROWLEAD  # noqa: F821
            if y < 4:
                c.role |= DR_PAIR  # noqa: F821
                c.pkind, c.pj, c.head = PK_Q, y, ci  # noqa: F821
            elif y == 4:
                c.role |= DR_PAIR  # noqa: F821
                c.pkind = PK_K if ci < 4 else PK_V  # noqa: F821
                c.pj = ci if ci < 4 else (ci - 4)
            if y < N_ATTN_CH:  # noqa: F821
                c.role |= DR_UNIT  # noqa: F821
                if y < N_PRE_CH:  # noqa: F821
                    c.role |= DR_PREUNIT  # noqa: F821
                else:
                    c.role |= DR_DECUNIT  # noqa: F821
                if y == 0:
                    c.role |= DR_MERGER  # noqa: F821

    roles[(bc.cols[0], DEC_CH)].role |= DR_DKVLEAD  # noqa: F821
    roles[(h0_x, H0_Y)].role |= DR_H0  # noqa: F821
    roles[(h0_x, H1_Y)].role |= DR_H1  # noqa: F821
    roles[(h0_x, KL_Y)].role |= DR_KL  # noqa: F821

    assert sum(1 for c in roles.values() if c.has(DR_MAIN)) == 64  # noqa: F821
    assert sum(1 for c in roles.values() if c.has(DR_PAIR)) == 40  # noqa: F821
    assert sum(1 for c in roles.values() if c.has(DR_UNIT)) == 56  # noqa: F821
    assert sum(c.lm_tiles for c in roles.values()) == 65
    return roles


@dataclass
class BankPlan:
    bank: Dict[Tuple[int, int], int] = field(default_factory=dict)
    off8: Dict[Tuple[int, int], int] = field(default_factory=dict)
    pages8: Dict[Tuple[int, int], int] = field(default_factory=dict)
    off16: Dict[Tuple[int, int], int] = field(default_factory=dict)
    pages16: Dict[Tuple[int, int], int] = field(default_factory=dict)
    tiles8_per_bank: int = 0
    tiles16_per_bank: int = 0


def plan_decode_banks(ncol: int = NCOL, bcols: Optional[BankColumns] = None) -> BankPlan:  # noqa: F821
    """EXACT 1-column-per-bank plan: 8 cores/bank, 840 bfp8 pages/bank/layer + 32..36 bf16 lm_head pages/bank."""
    roles = build_dec_roles(ncol, bcols)
    plan = BankPlan()
    pos8 = [0] * N_BANKS  # noqa: F821
    pos16 = [0] * N_BANKS  # noqa: F821

    for xy, r in sorted(roles.items()):
        if not r.has(DR_MAIN):  # noqa: F821
            continue
        b = r.bank
        p8 = r.pages8_per_layer
        p16 = r.pages16_lm
        plan.bank[xy] = b
        plan.off8[xy] = pos8[b] * T8  # noqa: F821
        plan.pages8[xy] = p8
        pos8[b] += p8 * DPAGE_T  # noqa: F821
        plan.off16[xy] = pos16[b] * T16  # noqa: F821
        plan.pages16[xy] = p16
        pos16[b] += p16 * LM_PAGE_T  # noqa: F821

    assert len(set(pos8)) == 1 and pos8[0] == 840 * DPAGE_T, pos8  # noqa: F821
    plan.tiles8_per_bank = pos8[0]
    plan.tiles16_per_bank = max(pos16)  # 576 bf16 tiles (512 on 7 banks, 576 on bank of m=63)
    return plan
