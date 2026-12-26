# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host geometry mirror of ``kernels_dec/dec_defs.hpp`` for Stage 3B (SUBTASK_DECODE, 3-cam + full 257k lm_head, ZERO UMD)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from tt_lerobot.megakernel.common import resolve_dispatch_profile

KDIR_DEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_dec")
DEC_DEFS_PATH = os.path.join(KDIR_DEC, "dec_defs.hpp")


def parse_dec_defs(path: str = DEC_DEFS_PATH, ncol: int = 11) -> Dict[str, int]:
    if ncol not in (11, 12):
        raise ValueError(f"SUBTASK_DECODE runs on 11 or 12 columns, not {ncol}")
    out: Dict[str, int] = {}
    lit = re.compile(r"^\s*constexpr\s+uint32_t\s+([A-Z_0-9]+)\s*=\s*([0-9]+)\s*;")
    tern = re.compile(
        r"^\s*constexpr\s+uint32_t\s+([A-Z_0-9]+)\s*=\s*NCOL\s*==\s*11\s*\?\s*([0-9]+)\s*:\s*([0-9]+)\s*;"
    )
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
MAX_SUBTASK_DECODE_STEPS = 128  # 2 passes x MAX_DEC_PASS(2) x 32 = 128 tokens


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


def dec_cb_table(lm_bfp8: bool = False) -> List[CBSpec]:
    w16_pages = 1 if lm_bfp8 else W16_RING_PAGES  # noqa: F821
    cbs = [
        CBSpec(CB_IN0, "bf16", D_T),  # noqa: F821
        CBSpec(CB_HG, "bf16", KG_H_TILES),  # noqa: F821
        CBSpec(CB_W8, "bfp8", W8_RING_PAGES * DPAGE_T),  # noqa: F821
        CBSpec(CB_W16, "bf16", w16_pages * LM_PAGE_T),  # noqa: F821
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
        CBSpec(CB_S_OUT, "fp32", 2 * LM_CT),  # noqa: F821
        CBSpec(CB_EMB, "bf16", 1),  # noqa: F821
        CBSpec(CB_SYNC, "raw", 1),  # noqa: F821
    ]
    assert sorted(c.cb_id for c in cbs) == list(range(N_CBS))  # noqa: F821
    return cbs


def dec_l1_bytes(lm_bfp8: bool = False) -> int:
    return sum(c.total_bytes for c in dec_cb_table(lm_bfp8=lm_bfp8))


@dataclass(frozen=True)
class BankColumns:
    """Dynamically discovered 1-column-per-DRAM-bank logical layout (Chip 2 east_x=5, Chips 0/1/3 east_x=6)."""

    cols: Tuple[int, ...]
    col_banks: Tuple[int, ...]
    east_x: int


def discover_bank_columns(device=None) -> BankColumns:
    """Query optimal NOC_0 DRAM-bank workers dynamically (NEVER hardcodes Chip 2 vs 0/1/3 coordinates!)."""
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
    lm_tile0: int = 0
    lm_groups: int = 0
    bank: int = 0

    def has(self, b: int) -> bool:
        return bool(self.role & b)

    @property
    def pages8_per_layer(self) -> int:
        if not self.has(DR_MAIN):  # noqa: F821
            return 0
        return 108 if self.has(DR_PAIR) else 100  # noqa: F821

    def pages_lm(self, lm_bfp8: bool) -> int:
        # Per ct=4 group (K=64, N=4 -> 256 tiles): 16 pages of 16 bfp8 tiles, OR 32 pages of 8 bf16 tiles!
        return self.lm_groups * (16 if lm_bfp8 else 32)


def build_dec_roles(ncol: int = NCOL, bcols: Optional[BankColumns] = None) -> Dict[Tuple[int, int], DecCoreInfo]:  # noqa: F821
    bc = bcols if bcols is not None else discover_bank_columns(None)
    h0_x = 10 if ncol == 11 else 11
    roles = {(x, y): DecCoreInfo((x, y)) for x in range(ncol) for y in range(GRID_Y)}  # noqa: F821

    # Total ct=4 vocab groups for 257,152 = 8,036 tiles: 2,009 groups across 64 cores.
    # Round-robin extra 25 groups by (y * 8 + ci < 25) -> 251..252 groups per DRAM bank (0.4% skew!).
    total_groups = -(-VOCAB_TILES // LM_CT)  # 2009  # noqa: F821
    base_g = total_groups // 64  # 31
    rem_g = total_groups % 64  # 25

    tile_cursor = 0
    for ci, x in enumerate(bc.cols):
        b = bc.col_banks[ci]
        for y in range(8):
            c = roles[(x, y)]
            c.ci = ci
            c.bank = b
            c.role |= DR_MAIN  # noqa: F821
            c.owner_m = ci * 8 + y
            c.lm_groups = base_g + (1 if (y * 8 + ci) < rem_g else 0)
            c.lm_tile0 = tile_cursor
            tile_cursor += c.lm_groups * LM_CT  # noqa: F821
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

    assert tile_cursor == VOCAB_TILES, (tile_cursor, VOCAB_TILES)  # noqa: F821
    assert sum(1 for c in roles.values() if c.has(DR_MAIN)) == 64  # noqa: F821
    assert sum(1 for c in roles.values() if c.has(DR_PAIR)) == 40  # noqa: F821
    assert sum(1 for c in roles.values() if c.has(DR_UNIT)) == 56  # noqa: F821
    return roles


@dataclass
class BankPlan:
    bank: Dict[Tuple[int, int], int] = field(default_factory=dict)
    off8: Dict[Tuple[int, int], int] = field(default_factory=dict)
    pages8: Dict[Tuple[int, int], int] = field(default_factory=dict)
    off_lm: Dict[Tuple[int, int], int] = field(default_factory=dict)
    pages_lm: Dict[Tuple[int, int], int] = field(default_factory=dict)
    tiles8_per_bank: int = 0
    tiles_lm_per_bank: int = 0


def plan_decode_banks(
    ncol: int = NCOL,  # noqa: F821
    bcols: Optional[BankColumns] = None,
    *,
    lm_bfp8: bool = False,
) -> BankPlan:
    """EXACT 1-column-per-bank plan: 840 bfp8 pages/bank/layer + balanced 251..252 ct=4 lm_head groups/bank."""
    roles = build_dec_roles(ncol, bcols)
    plan = BankPlan()
    pos8 = [0] * N_BANKS  # noqa: F821
    pos_lm = [0] * N_BANKS  # noqa: F821

    lm_tb = T8 if lm_bfp8 else T16  # noqa: F821
    lm_pt = DPAGE_T if lm_bfp8 else LM_PAGE_T  # noqa: F821

    for xy, r in sorted(roles.items()):
        if not r.has(DR_MAIN):  # noqa: F821
            continue
        b = r.bank
        p8 = r.pages8_per_layer
        plm = r.pages_lm(lm_bfp8)
        plan.bank[xy] = b
        plan.off8[xy] = pos8[b] * T8  # noqa: F821
        plan.pages8[xy] = p8
        pos8[b] += p8 * DPAGE_T  # noqa: F821
        plan.off_lm[xy] = pos_lm[b] * lm_tb
        plan.pages_lm[xy] = plm
        pos_lm[b] += plm * lm_pt

    assert len(set(pos8)) == 1 and pos8[0] == 840 * DPAGE_T, pos8  # noqa: F821
    plan.tiles8_per_bank = pos8[0]
    plan.tiles_lm_per_bank = max(pos_lm)
    return plan
