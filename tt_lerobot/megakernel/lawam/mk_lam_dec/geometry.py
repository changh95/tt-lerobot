# SPDX-License-Identifier: Apache-2.0
"""LAM_DECODER megakernel geometry (host mirror of ``kernels/ld_defs.hpp``)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "ld_defs.hpp")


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


def split(total: int, parts: int) -> List[int]:
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


@dataclass
class Column:
    x: int
    h0: int
    nh: int
    n0: int
    nx: int
    f0: int
    nf: int
    y0: int
    ny: int

    @property
    def block_tiles(self) -> int:
        # Shared block weights only: qkv + o + ff1 + ff2 (6 AdaLN mods live in separate per-row mod_arena!)
        return (
            self.nh * HD_T * (D_T + 1)
            + self.nx * (D_T + 1)
            + self.nf * (D_T + 1)
            + self.nx * (F_T + 1)
        )

    @property
    def mod_tiles(self) -> int:
        return self.nx * (D_T + 1)

    @property
    def proj_in_tiles(self) -> int:
        return self.nx * (IN_T + 1)

    @property
    def proj_out_tiles(self) -> int:
        return self.ny * (D_T + 1)

    @staticmethod
    def _pages(t: int) -> int:
        return -(-t // PAGE_TILES)

    @property
    def block_pages(self) -> int:
        return self._pages(self.block_tiles)

    @property
    def mod_pages(self) -> int:
        return self._pages(self.mod_tiles)

    @property
    def proj_in_pages(self) -> int:
        return self._pages(self.proj_in_tiles)

    @property
    def proj_out_pages(self) -> int:
        return self._pages(self.proj_out_tiles)

    @property
    def bpad(self) -> int:
        return self.block_pages * PAGE_TILES - self.block_tiles

    @property
    def mpad(self) -> int:
        return self.mod_pages * PAGE_TILES - self.mod_tiles


def balance_columns(c: int) -> List[Column]:
    nh = split(NHU, c)
    load = [h * HD_T * (D_T + 1) for h in nh]
    nx, nf, ny = [0] * c, [0] * c, [0] * c
    for size in sorted(split(D_T, c), reverse=True):
        i = min((i for i in range(c) if nx[i] == 0), key=lambda i: (load[i], i))
        nx[i] = size
        load[i] += size * (7 * (D_T + 1) + (F_T + 1))
    for size in sorted(split(F_T, c), reverse=True):
        i = min((i for i in range(c) if nf[i] == 0), key=lambda i: (load[i], i))
        nf[i] = size
        load[i] += size * (D_T + 1)
    for size in sorted(split(IN_T, c), reverse=True):
        i = min((i for i in range(c) if ny[i] == 0), key=lambda i: (load[i], i))
        ny[i] = size
    cols, h0, n0, f0, y0 = [], 0, 0, 0, 0
    for i in range(c):
        cols.append(Column(i, h0, nh[i], n0, nx[i], f0, nf[i], y0, ny[i]))
        h0, n0, f0, y0 = h0 + nh[i], n0 + nx[i], f0 + nf[i], y0 + ny[i]
    assert (h0, n0, f0, y0) == (NHU, D_T, F_T, IN_T)
    assert max(nx) <= NX_MAX and min(nx) >= 2 and max(ny) <= NY_MAX and min(ny) >= 2
    assert max(nf) <= NF_MAX and max(nh) <= NH_MAX and max(nf) <= FB * FB_BLKS
    return cols


def head_rects(gx: int, gy: int) -> List[Tuple[int, int, int, int]]:
    """16 disjoint rectangles partitioning gx x gy: 8 column groups x 2 row groups."""
    cs, rs = split(gx, 8), split(gy, 2)
    out = []
    y0 = 0
    for rh in rs:
        x0 = 0
        for cw in cs:
            out.append((x0, y0, x0 + cw - 1, y0 + rh - 1))
            x0 += cw
        y0 += rh
    assert len(out) == NHEAD
    return out


@dataclass
class Geometry:
    gx: int
    gy: int
    cols: List[Column]
    rects: List[Tuple[int, int, int, int]] = field(default_factory=list)
    items: Dict[int, List[int]] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.gx * self.gy

    def core(self, idx: int) -> Core:
        return (idx % self.gx, idx // self.gx)

    @property
    def hub_idx(self) -> int:
        return self.n - 1

    @property
    def qf_idx(self) -> int:
        return 8 * self.gx  # core (0, 8): non-band row 8!

    @property
    def n_band(self) -> int:
        return self.gx * M

    def rect_cores(self, h: int) -> List[int]:
        x0, y0, x1, y1 = self.rects[h]
        return [y * self.gx + x for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]

    def head_of(self, idx: int) -> int:
        x, y = self.core(idx)
        for h, (x0, y0, x1, y1) in enumerate(self.rects):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return h
        raise AssertionError(idx)

    def kv_reader(self, h: int) -> int:
        x0, y0, x1, y1 = self.rects[h]
        return y1 * self.gx + x1

    def page0(self, x: int, kind: str) -> int:
        return sum(getattr(c, kind + "_pages") for c in self.cols[:x])

    def mod_page0(self, x: int, p: int) -> int:
        return sum(6 * c.mod_pages for c in self.cols[:x]) + p * self.cols[x].mod_pages


def build(gx: int, gy: int) -> Geometry:
    assert 8 <= gx <= C_MAX and gy >= M + 2
    g = Geometry(gx, gy, balance_columns(gx), rects=head_rects(gx, gy))
    for h in range(NHEAD):
        cores = g.rect_cores(h)
        for r in range(M):
            g.items.setdefault(cores[r % len(cores)], []).append(h * 16 + r)
    assert all(len(v) <= 2 for v in g.items.values())
    return g


@dataclass
class CB:
    cb_ids: Tuple[Tuple[int, str, int, bool], ...]
    total_bytes: int


def cb_table(slots: int = 24) -> List[CB]:
    t = lambda i, f, n, u=False: CB(((i, f, T16 if f == "bf16" else T32, u),), n * (T16 if f == "bf16" else T32))
    return [
        CB(((CB_W, "bfp8", T8, False),), slots * PAGE_TILES * T8),
        t(CB_INX, "bf16", D_T),
        CB(((CB_INF, "bfp8", T8, False), (CB_INA, "bf16", T16, False), (CB_HT, "bf16", T16, False)), INF_CAP * T8),
        t(CB_X, "fp32", NX_MAX, True),
        t(CB_STAT, "fp32", C_MAX),
        t(CB_SUM, "fp32", 2),
        t(CB_STO, "fp32", 1),
        t(CB_TOT, "fp32", 1),
        CB(((CB_MU, "fp32", T32, False), (CB_MU32, "fp32", T32, True)), N_MU * T32),
        t(CB_MOD, "fp32", 2 * 6 * NX_MAX, True),
        t(CB_C, "bf16", D_T),
        t(CB_OUT, "bf16", OUT_CAP),
        CB(((CB_FO, "bfp8", T8, False),), 2 * FO_CAP * T8),
        t(CB_CONST, "bf16", N_CONST),
        t(CB_KK, "bf16", M * HD_T),
        t(CB_VV, "bf16", M * HD_T),
        t(CB_AQ, "bf16", 2 * HD_T),
        CB(((CB_A32, "fp32", T32, True), (CB_AP, "fp32", T32, False), (CB_PB, "fp32", T32, True)), 2 * M * T32),
        t(CB_S16, "bf16", M),
        t(CB_M, "bf16", 1),
        t(CB_MF, "fp32", 1, True),
        CB(((CB_SYNC, "raw", SYNC_BYTES, False),), SYNC_BYTES),
        t(CB_QFW, "bf16", QFW_CAP),
        CB(((CB_WMOD, "bfp8", T8, False),), MOD_SLOTS * PAGE_TILES * T8),
        t(CB_MODO, "fp32", NX_MAX),
    ]


def core_args(g: Geometry, noc: Callable[[Core], Core]) -> Dict[Core, List[int]]:
    out = {}
    for idx in range(g.n):
        x, y = g.core(idx)
        col = g.cols[x]
        a = [0] * N_RT_ARGS
        role = 0
        if y < M:
            role |= R_BAND
        if y == 0:
            role |= R_FEED
        if idx == g.hub_idx:
            role |= R_HUB
        if idx == g.qf_idx:
            role |= R_QF
        h = g.head_of(idx)
        if g.kv_reader(h) == idx:
            role |= R_KVR
        a[A_IDX], a[A_ROLE], a[A_X], a[A_Y] = idx, role, x, y
        a[A_H0], a[A_NH], a[A_N0], a[A_NX] = col.h0, col.nh, col.n0, col.nx
        a[A_F0], a[A_NF], a[A_Y0], a[A_NY] = col.f0, col.nf, col.y0, col.ny
        a[A_BPAD] = col.bpad
        its = g.items.get(idx, [])
        a[A_NIT] = len(its)
        for k, it in enumerate(its):
            a[A_IT0 + k] = it
        a[A_HEAD] = h
        rx0, ry0, rx1, ry1 = g.rects[h]
        (a[A_RX0], a[A_RY0]), (a[A_RX1], a[A_RY1]) = noc((rx0, ry0)), noc((rx1, ry1))
        a[A_RN] = len(g.rect_cores(h))
        a[A_FX], a[A_FY] = noc((x, 0))
        a[A_COLY0] = noc((x, 1))[1]
        a[A_COLY1] = noc((x, M - 1))[1]
        a[A_ROWX0] = noc((0, y))[0]
        a[A_ROWX1] = noc((g.gx - 1, y))[0]
        for yy in range(M):
            a[A_NOCY0 + yy] = noc((x, yy))[1]
        a[A_P0B], a[A_NPB] = g.page0(x, "block"), col.block_pages
        a[A_P0I], a[A_NPI] = g.page0(x, "proj_in"), col.proj_in_pages
        a[A_P0O], a[A_NPO] = g.page0(x, "proj_out"), col.proj_out_pages
        if y < 6:
            a[A_P0M], a[A_NPM], a[A_MPAD] = g.mod_page0(x, y), col.mod_pages, col.mpad
        else:
            a[A_P0M], a[A_NPM], a[A_MPAD] = 0, 0, 0
        out[(x, y)] = a
    return out


def rect_of(g: Geometry, noc: Callable[[Core], Core]) -> List[int]:
    x0, y0 = noc((0, 0))
    x1, y1 = noc((g.gx - 1, g.gy - 1))
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
