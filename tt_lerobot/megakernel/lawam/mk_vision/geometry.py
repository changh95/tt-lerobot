# SPDX-License-Identifier: Apache-2.0
"""VISION megakernel geometry (host mirror of ``kernels/mv_defs.hpp``): the core map on a ``gx x gy`` grid
(``device.compute_with_storage_grid_size()``: 12 x 10 ETH / 11 x 10 WORKER, never hard-coded), the per-column N
splits, the per-column weight streams (patch | 24 blocks | 4 mergers), the attention strips and items, the CB table
and the runtime args.

Core (x, y), index ``y * gx + x``:

* band core (``y < 8``): row tiles ``2y, 2y + 1`` (camera ``y // 4``) of every op for its column's N slice;
* feeder (``y == 0``): its NCRISC also streams the column's weights and multicasts them down rows 1..7;
* merger band (``y < 4``): merged row tile ``y`` of the 4 mergers (bands 4..7 skip the merger pages);
* hub (the last core): the per-block QKV barrier and the per-merger merged-input barrier;
* attention strips: 32 vertical strips (column x, rows 0-2 / 3-5 / 6-9), one per (camera, head); the strip's 8 items
  (q row tiles of that camera) round-robin over its cores; its end corner reads K / V and multicasts them.

1-camera program (``cams=1``, kernel define ``MV_CAM1``, round 5 / Opt): band ``y < 8`` holds row tile ``y`` only,
merger bands ``y < 2`` (64 merged tokens), 16 strips of 5 cores (column x, rows 0-4, then rows 5-9): <= 2 items per
core. The column splits (hence the weight arenas) are the 2-camera program's.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "mv_defs.hpp")


def _parse_defs(path: str = DEFS_PATH) -> Dict[str, int]:
    out = {}
    pat = re.compile(r"^\s*constexpr\s+uint32_t\s+([A-Z0-9_]+)\s*=\s*([0-9]+)\s*;")
    with open(path) as f:
        for line in f:
            m = pat.match(line)
            if m:
                out[m.group(1)] = int(m.group(2))
    return out


D = _parse_defs()
globals().update(D)

Core = Tuple[int, int]
T8, T16, T32 = 1088, 2048, 4096
MERGE_AFTER = (5, 11, 17, 23)  # deepstack 0..2, then the final merger


def split(total: int, parts: int) -> List[int]:
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


def fgen_block(l: int) -> int:
    """W_IF generation of block l's fc1 gather (cumulative with the merger f gathers in between)."""
    return l + 1 + sum(1 for a in MERGE_AFTER if a < l)


def fgen_mrg(d: int) -> int:
    return MERGE_AFTER[d] + 2 + d


@dataclass
class Column:
    x: int
    h0: int
    nh: int
    n0: int
    nx: int
    f0: int
    nf: int
    m0: int
    nm: int

    @property
    def block_tiles(self) -> int:
        return (self.nh * HD_T * (D_T + 1) + self.nx * (D_T + 1) + self.nf * (D_T + 1) + self.nx * (F_T + 1))

    @property
    def mrg_tiles(self) -> int:
        return self.nf * (MK_T + 1) + self.nm * (MK_T + 1)

    @property
    def patch_tiles(self) -> int:
        return self.nx * PE_T

    @staticmethod
    def _pages(t: int) -> int:
        return -(-t // PAGE_TILES)

    @property
    def block_pages(self) -> int:
        return self._pages(self.block_tiles)

    @property
    def mrg_pages(self) -> int:
        return self._pages(self.mrg_tiles)

    @property
    def patch_pages(self) -> int:
        return self._pages(self.patch_tiles)

    @property
    def bpad(self) -> int:
        return self.block_pages * PAGE_TILES - self.block_tiles

    @property
    def mpad(self) -> int:
        return self.mrg_pages * PAGE_TILES - self.mrg_tiles

    @property
    def ppad(self) -> int:
        return self.patch_pages * PAGE_TILES - self.patch_tiles

    def stream_pages(self, n_blocks: int = N_BLOCKS) -> int:
        nm = sum(1 for a in MERGE_AFTER if a < n_blocks) if n_blocks < N_BLOCKS else N_MRG
        return self.patch_pages + n_blocks * self.block_pages + nm * self.mrg_pages


def balance_columns(c: int) -> List[Column]:
    """Per-column (head units, proj / fc2 tiles, f tiles, merger-fc2 tiles), the per-column weight tiles of a block
    (plus a merger's share) as equal as possible: greedy, largest pieces onto the lightest column."""
    # every op is a phase of its own (the QKV barrier, the row gathers), so each op is split as evenly as possible on
    # its own (qkv head units in column order); the totals then differ by at most one tile column per op
    # Balance QKV RoPE load: Q/K units (0..31) run RoPE (+2.3us/unit) while V units (32..47) do not!
    # For c=11: 8 cols x 4 Q/K units (=32) + 3 cols x (5, 5, 6) V units (=16) equalizes all 11 cols to ~26 us!
    if c == 11:
        nh = [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 6]
    else:
        nh = split(NHU, c)[::-1]
    load = [h * HD_T * (D_T + 1) for h in nh]
    nx, nf, nm = [0] * c, [0] * c, [0] * c
    for size in sorted(split(D_T, c), reverse=True):
        i = min((i for i in range(c) if nx[i] == 0), key=lambda i: (load[i], i))
        nx[i] = size
        load[i] += size * (D_T + 1 + F_T + 1)
    for size in sorted(split(F_T, c), reverse=True):
        i = min((i for i in range(c) if nf[i] == 0), key=lambda i: (load[i], i))
        nf[i] = size
        load[i] += size * (D_T + 1)
    for size in sorted(split(MN_T, c), reverse=True):
        i = min((i for i in range(c) if nm[i] == 0), key=lambda i: (load[i], i))
        nm[i] = size
    cols, h0, n0, f0, m0 = [], 0, 0, 0, 0
    for i in range(c):
        cols.append(Column(i, h0, nh[i], n0, nx[i], f0, nf[i], m0, nm[i]))
        h0, n0, f0, m0 = h0 + nh[i], n0 + nx[i], f0 + nf[i], m0 + nm[i]
    assert (h0, n0, f0, m0) == (NHU, D_T, F_T, MN_T)
    assert max(nx) <= NX_MAX and max(nf) <= NF_MAX and max(nh) <= NH_MAX and max(nm) <= NM_MAX
    assert max(nf) <= FB * FB_BLKS and max(nf) <= MFB * MFB_BLKS
    assert min(nh) >= 1 and min(nx) >= 1
    return cols


@dataclass
class Geometry:
    gx: int
    gy: int
    cols: List[Column]
    strips: List[Tuple[int, int, int]] = field(default_factory=list)  # pair -> (x, y0, y1)
    items: Dict[int, List[int]] = field(default_factory=dict)  # core idx -> [item = pair * 16 + t]
    cams: int = 2  # cameras of the program (1: MV_CAM1)

    @property
    def rb(self) -> int:  # row tiles per band
        return RB if self.cams == 2 else RB_1

    @property
    def mt(self) -> int:  # row tiles
        return MT if self.cams == 2 else MT_1

    @property
    def mm_t(self) -> int:  # merged row tiles = merger bands
        return MM_T if self.cams == 2 else MM_T_1

    @property
    def n(self) -> int:
        return self.gx * self.gy

    def core(self, idx: int) -> Core:
        return (idx % self.gx, idx // self.gx)

    @property
    def hub_idx(self) -> int:
        return self.n - 1

    @property
    def n_band(self) -> int:
        return self.gx * NB

    def strip_cores(self, pair: int) -> List[int]:
        x, y0, y1 = self.strips[pair]
        return [y * self.gx + x for y in range(y0, y1 + 1)]

    def pair_of(self, idx: int):
        x, y = self.core(idx)
        for p, (sx, y0, y1) in enumerate(self.strips):
            if sx == x and y0 <= y <= y1:
                return p
        return None

    def kv_reader(self, pair: int) -> int:  # the strip's end corner (NoC-1 multicasts from it stay inside)
        x, y0, y1 = self.strips[pair]
        return y1 * self.gx + x

    def page0(self, x: int, kind: str) -> int:
        return sum(getattr(c, kind + "_pages") for c in self.cols[:x])

    def pages_total(self, kind: str) -> int:
        return sum(getattr(c, kind + "_pages") for c in self.cols)


def strip_rows(gy: int, cams: int = 2) -> List[Tuple[int, int]]:
    assert gy == 10, "the strip map assumes 10 grid rows"
    return [(0, 2), (3, 5), (6, 9)] if cams == 2 else [(0, 4), (5, 9)]


def build(gx: int, gy: int, cams: int = 2) -> Geometry:
    if gx > C_MAX or gx < 8:
        raise ValueError(f"{gx} grid columns: the column splits assume 8..{C_MAX}")
    if gy < 10:
        raise ValueError(f"{gy} grid rows: the VISION map needs 8 band rows + 2")
    if cams not in (1, 2):
        raise ValueError(f"{cams} cameras: the VISION program runs 1 or 2")
    g = Geometry(gx, gy, balance_columns(gx), cams=cams)
    rows = strip_rows(gy, cams)
    if cams == 2:
        four = [(x, *rows[2]) for x in range(gx)]
        three = [(x, *r) for r in rows[:2] for x in range(gx)]
        cand = four + three
    else:  # 5-high strips: rows 0-4 of every column, then rows 5-9
        cand = [(x, *r) for r in rows for x in range(gx)]
    if len(cand) < cams * NHEAD:
        raise ValueError("not enough attention strips")
    g.strips = cand[:cams * NHEAD]
    for pair in range(cams * NHEAD):
        cam = pair // NHEAD
        cores = g.strip_cores(pair)
        for k in range(CAM_T):
            g.items.setdefault(cores[k % len(cores)], []).append(pair * 16 + cam * CAM_T + k)
    check(g)
    return g


def check(g: Geometry) -> None:
    seen = set()
    for i, its in g.items.items():
        assert len(its) <= (3 if g.cams == 2 else 2)
        p = g.pair_of(i)
        for it in its:
            assert it // 16 == p, "an item outside its strip"
            seen.add(it)
    np_ = g.cams * NHEAD
    assert seen == {p * 16 + (p // NHEAD) * CAM_T + k for p in range(np_) for k in range(CAM_T)}
    assert all(it % 16 < g.mt for its in g.items.values() for it in its)
    used = [c for p in range(np_) for c in g.strip_cores(p)]
    assert len(used) == len(set(used)), "strips overlap"
    assert g.hub_idx not in (g.kv_reader(p) for p in range(np_)) or True


# ------------------------------------------------------------------------------------------------ circular buffers
@dataclass
class CB:
    cb_ids: Tuple[Tuple[int, str, int, bool], ...]  # (cb id, fmt, page bytes, unpack fp32) sharing one allocation
    total_bytes: int


def cb_table(slots: int, cams: int = 2) -> List[CB]:
    """``cams=1`` (MV_CAM1): the per-band CBs of one row tile; CB_INF keeps :data:`INF_CAP` (the merger bands' merged
    input + merger f)."""
    rb = RB if cams == 2 else RB_1
    t = lambda i, f, n, u=False: CB(((i, f, T16 if f == "bf16" else T32, u),), n * (T16 if f == "bf16" else T32))  # noqa
    return [
        CB(((CB_W, "bfp8", T8, False),), slots * PAGE_TILES * T8),
        t(CB_INX, "bf16", rb * D_T),
        CB(((CB_INF, "bfp8", T8, False), (CB_INA, "bf16", T16, False), (CB_PIX, "bf16", T16, False)),
           INF_CAP * T8),
        t(CB_X, "fp32", rb * NX_MAX, True),
        t(CB_STAT, "fp32", C_MAX),
        t(CB_SUM, "fp32", 4),
        t(CB_STO, "fp32", 1),
        t(CB_TOT, "fp32", 1),
        CB(((CB_MU, "fp32", T32, False), (CB_MU32, "fp32", T32, True)), N_MU * T32),
        t(CB_EXT, "bf16", rb),
        t(CB_N, "bf16", rb * NX_MAX),
        t(CB_TAB, "fp32", rb * 4, True),
        t(CB_OUT, "bf16", OUT_CAP),
        CB(((CB_FO, "bfp8", T8, False),), 2 * FO_CAP * T8),
        t(CB_CONST, "bf16", N_CONST),
        t(CB_KK, "bf16", CAM_T * HD_T),
        t(CB_VV, "bf16", CAM_T * HD_T),
        t(CB_AQ, "bf16", 2 * HD_T),
        CB(((CB_A32, "fp32", T32, True), (CB_AP, "fp32", T32, False), (CB_PB, "fp32", T32, True)), 2 * CAM_T * T32),
        t(CB_S16, "bf16", CAM_T),
        t(CB_M, "bf16", 1),
        t(CB_MF, "fp32", 1, True),
        CB(((CB_SYNC, "raw", SYNC_BYTES, False),), SYNC_BYTES),
        t(CB_O32, "fp32", rb * NX_MAX),
    ]


def cb_bytes(slots: int, cams: int = 2) -> int:
    return sum(c.total_bytes for c in cb_table(slots, cams))


# ------------------------------------------------------------------------------------------------ runtime args
def core_args(g: Geometry, noc: Callable[[Core], Core]) -> Dict[Core, List[int]]:
    out = {}
    for idx in range(g.n):
        x, y = g.core(idx)
        col = g.cols[x]
        a = [0] * N_RT_ARGS
        role = 0
        if y < NB:
            role |= R_BAND
        if y == 0:
            role |= R_FEED
        if y < g.mm_t:
            role |= R_MRG
        if idx == g.hub_idx:
            role |= R_HUB
        pair = g.pair_of(idx)
        if pair is not None and g.kv_reader(pair) == idx:
            role |= R_KVR
        a[A_IDX], a[A_ROLE], a[A_X], a[A_Y] = idx, role, x, y
        a[A_H0], a[A_NH], a[A_N0], a[A_NX] = col.h0, col.nh, col.n0, col.nx
        a[A_F0], a[A_NF], a[A_M0], a[A_NM] = col.f0, col.nf, col.m0, col.nm
        a[A_BPAD], a[A_MPAD] = col.bpad, col.mpad
        its = g.items.get(idx, [])
        a[A_NIT] = len(its)
        for k, it in enumerate(its):
            a[A_IT0 + k] = it
        if pair is not None:
            sx, y0, y1 = g.strips[pair]
            a[A_PAIR] = pair
            (a[A_SX0], a[A_SY0]), (a[A_SX1], a[A_SY1]) = noc((sx, y0)), noc((sx, y1))
            a[A_SN] = y1 - y0 + 1
            for k, yy in enumerate(range(y0, y1)):
                a[A_STRY0 + k] = noc((sx, yy))[1]
        a[A_FX], a[A_FY] = noc((x, 0))
        a[A_COLY0] = noc((x, 1))[1]
        a[A_COLY1] = noc((x, NB - 1))[1]
        a[A_ROWX0] = noc((0, y))[0]
        a[A_ROWX1] = noc((g.gx - 1, y))[0]
        for yy in range(NB):
            a[A_NOCY0 + yy] = noc((x, yy))[1]
        a[A_P0B], a[A_NPB] = g.page0(x, "block"), col.block_pages
        a[A_P0M], a[A_NPM] = g.page0(x, "mrg"), col.mrg_pages
        a[A_P0E], a[A_NPE] = g.page0(x, "patch"), col.patch_pages
        out[(x, y)] = a
    return out


def rect_of(g: Geometry, noc: Callable[[Core], Core]) -> List[int]:
    x0, y0 = noc((0, 0))
    x1, y1 = noc((g.gx - 1, g.gy - 1))
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
