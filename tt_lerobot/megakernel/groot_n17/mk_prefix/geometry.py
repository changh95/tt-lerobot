# SPDX-License-Identifier: Apache-2.0
"""Geometry, attention partitioning, and L1 CB table for GR00T-N1.7 Stage 2A (GR00T_PREFIX)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "gp_defs.hpp")


def _parse_defs(path: str = DEFS_PATH) -> Dict[str, int]:
    out: Dict[str, int] = {}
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
CB_LIMIT = 1380 * 1024


def split(total: int, parts: int) -> List[int]:
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


@dataclass
class Column:
    x: int
    h0: int
    nh: int
    v0: int
    nv: int
    n0: int
    nx: int
    f0: int
    nf: int

    def op_tiles(self) -> Dict[str, int]:
        return {
            "qkv": self.nh * HD_T * D_T + self.nv * D_T,
            "o": self.nx * D_T,
            "gu": 2 * self.nf * D_T,
            "down": self.nx * F_T,
        }

    @property
    def layer_tiles(self) -> int:
        return sum(self.op_tiles().values())

    @property
    def layer_pages(self) -> int:
        return -(-self.layer_tiles // PAGE_TILES)

    @property
    def lpad(self) -> int:
        return self.layer_pages * PAGE_TILES - self.layer_tiles


def balance_columns(c: int) -> List[Column]:
    # 24 Q/K heads + 32 V col tiles: weight Q/K heads heavily (4 tiles + QK-Norm + RoPE!) so nh=3 cols get nv=0!
    nh = split(NQH + NKVH, c)
    nv = [0] * c
    qload = [h * (HD_T * D_T + 256) for h in nh]
    for _ in range(NKVH * HD_T):
        cands = [i for i in range(c) if nv[i] < NV_MAX]
        i = min(cands, key=lambda idx: (qload[idx], idx))
        nv[i] += 1
        qload[i] += D_T
    load = [nh[i] * HD_T * D_T + nv[i] * D_T for i in range(c)]
    nx, nf = [0] * c, [0] * c
    for size in sorted(split(D_T, c), reverse=True):
        i = min((i for i in range(c) if nx[i] == 0), key=lambda idx: (load[idx], idx))
        nx[i] = size
        load[i] += size * (D_T + F_T)
    for size in sorted(split(F_T, c), reverse=True):
        i = min((i for i in range(c) if nf[i] == 0), key=lambda idx: (load[idx], idx))
        nf[i] = size
        load[i] += size * 2 * D_T
    cols, h0, v0, n0, f0 = [], 0, 0, 0, 0
    for i in range(c):
        cols.append(Column(i, h0, nh[i], v0, nv[i], n0, nx[i], f0, nf[i]))
        h0 += nh[i]
        v0 += nv[i]
        n0 += nx[i]
        f0 += nf[i]
    assert (h0, v0, n0, f0) == (NQH + NKVH, NKVH * HD_T, D_T, F_T)
    assert max(nx) <= NX_MAX and max(nf) <= NF_MAX and max(nh) <= NH_MAX and max(nv) <= NV_MAX
    assert max(nf) <= GU_BLKS * GU_BLK
    return cols


def group_rects(gx: int, gy: int) -> List[Tuple[int, int, int, int]]:
    cs, rs = split(gx, 4), split(gy, 2)
    out = []
    y0 = 0
    for rh in rs:
        x0 = 0
        for cw in cs:
            out.append((x0, y0, x0 + cw - 1, y0 + rh - 1))
            x0 += cw
        y0 += rh
    assert len(out) == NKVH
    return out


def assign_items(cores: Sequence[int], heads: Sequence[int], rows: Sequence[int]) -> Dict[int, List[Tuple[int, int]]]:
    items = sorted(((h, r) for r in rows for h in heads), key=lambda it: (-(it[1] + 1), it[0]))
    load = {c: 0 for c in cores}
    out: Dict[int, List[Tuple[int, int]]] = {}
    for h, r in items:
        cands = [c for c in cores if len(out.get(c, [])) < MAX_IT]
        if not cands:
            raise ValueError("Exceeded MAX_IT attention items per core")
        i = min(cands, key=lambda c: (load[c], len(out.get(c, [])), c))
        out.setdefault(i, []).append((h, r))
        load[i] += r + 1
    return out


@dataclass
class Geometry:
    gx: int
    gy: int
    cols: List[Column]
    items: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    rects: List[Tuple[int, int, int, int]] = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.gx * self.gy

    @property
    def n_band(self) -> int:
        return self.gx * NB

    @property
    def hub_idx(self) -> int:
        return self.n - 1

    def core(self, idx: int) -> Core:
        return (idx % self.gx, idx // self.gx)

    def group_of(self, idx: int) -> int:
        x, y = self.core(idx)
        for gi, (x0, y0, x1, y1) in enumerate(self.rects):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return gi
        raise AssertionError(idx)

    def rect_cores(self, gi: int) -> List[int]:
        x0, y0, x1, y1 = self.rects[gi]
        return [y * self.gx + x for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]

    def kv_reader(self, gi: int) -> int:
        x0, y0, x1, y1 = self.rects[gi]
        return y1 * self.gx + x1

    def layer_pages_total(self) -> int:
        return sum(c.layer_pages for c in self.cols)

    def page0(self, x: int) -> int:
        return sum(c.layer_pages for c in self.cols[:x])


def build(gx: int, gy: int) -> Geometry:
    if gy < NB:
        raise ValueError(f"GR00T_PREFIX needs gy >= {NB}, got {gx}x{gy}")
    g = Geometry(gx, gy, balance_columns(gx))
    g.rects = group_rects(gx, gy)
    for gi in range(NKVH):
        cores = g.rect_cores(gi)
        g.items.update(assign_items(cores, (2 * gi, 2 * gi + 1), range(MT)))
    assert all(len(v) <= MAX_IT for v in g.items.values())
    return g


@dataclass
class CB:
    cb_ids: Tuple[Tuple[int, str, int, bool], ...]
    total_bytes: int


def cb_table(slots: int) -> List[CB]:
    t = lambda i, f, n, u=False: CB(((i, f, T16 if f == "bf16" else T32, u),), n * (T16 if f == "bf16" else T32))
    return [
        CB(((CB_W, "bfp8", T8, False),), slots * PAGE_TILES * T8),
        CB(
            (
                (CB_INX, "bfp8", T8, False),
                (CB_INA, "bfp8", T8, False),
                (CB_DP, "bf16", T16, False),
                (CB_O32, "fp32", T32, False),
            ),
            INX_CAP * T8,
        ),
        CB(
            (
                (CB_INF, "bfp8", T8, False),
                (CB_AKV, "bf16", T16, False),
                (CB_S16, "bf16", T16, False),
                (CB_A32, "fp32", T32, True),
                (CB_AP, "bf16", T16, False),
            ),
            INF_CAP * T8,
        ),
        t(CB_X, "fp32", 2 * RB * NX_MAX, True),  # double-buffered fp32 residual (24 tiles = 98,304 B)
        t(CB_STAT, "fp32", C_MAX),
        t(CB_STO, "fp32", 1),
        t(CB_SQ, "fp32", RB),
        t(CB_ACC, "fp32", RB * HD_T, True),
        CB(((CB_OUT, "bf16", T16, False), (CB_OUT8, "bfp8", T8, False)), OUT_CAP * T16),
        t(CB_GAM, "bf16", GAM_TILES),
        t(CB_TAB, "fp32", RB * 8, True),
        t(CB_CONST, "bf16", N_CONST),
        t(CB_M, "bf16", 1),
        t(CB_BAR, "bf16", 1),
        CB(((CB_SYNC, "raw", SYNC_BYTES, False),), SYNC_BYTES),
        t(CB_RS, "fp32", RB, True),
        CB(((CB_FO, "bfp8", T8, False),), 2 * FO_CAP * T8),
    ]


def cb_bytes(slots: int) -> int:
    return sum(c.total_bytes for c in cb_table(slots))


def core_args(g: Geometry, noc: Callable[[Core], Core], t0_list: Sequence[int]) -> Dict[Core, List[int]]:
    assert len(t0_list) == MT
    out: Dict[Core, List[int]] = {}
    for idx in range(g.n):
        x, y = g.core(idx)
        col = g.cols[x]
        a = [0] * N_RT_ARGS
        role = 0
        if y < NB:
            role |= R_BAND
        if y == 0:
            role |= R_FEED
        if idx == g.hub_idx:
            role |= R_HUB
        gi = g.group_of(idx)
        if g.kv_reader(gi) == idx:
            role |= R_KVR
        a[A_IDX], a[A_ROLE], a[A_X], a[A_Y] = idx, role, x, y
        a[A_H0], a[A_NH], a[A_V0], a[A_NV] = col.h0, col.nh, col.v0, col.nv
        a[A_N0], a[A_NX], a[A_F0], a[A_NF] = col.n0, col.nx, col.f0, col.nf
        a[A_LPAD] = col.lpad
        its = g.items.get(idx, [])
        a[A_NIT] = len(its)
        for k, (h, r) in enumerate(its):
            a[A_IT0 + k] = h * MT + r
        a[A_GRP] = gi
        x0, y0, x1, y1 = g.rects[gi]
        (a[A_GX0], a[A_GY0]), (a[A_GX1], a[A_GY1]) = noc((x0, y0)), noc((x1, y1))
        a[A_GN] = len(g.rect_cores(gi))
        if y < NB:
            a[A_T0_R0] = int(t0_list[2 * y])
            a[A_T0_R1] = int(t0_list[2 * y + 1])
        a[A_FX], a[A_FY] = noc((x, 0))
        a[A_COLY0] = noc((x, 1))[1]
        a[A_COLY1] = noc((x, NB - 1))[1]
        a[A_ROWX0] = noc((0, y))[0]
        a[A_ROWX1] = noc((g.gx - 1, y))[0]
        for yy in range(NB):
            a[A_NOCY0 + yy] = noc((x, yy))[1]
        a[A_NP] = col.layer_pages
        a[A_P0] = g.page0(x)
        out[(x, y)] = a
    return out


def rect_of(g: Geometry, noc: Callable[[Core], Core]) -> List[int]:
    x0, y0 = noc((0, 0))
    x1, y1 = noc((g.gx - 1, g.gy - 1))
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
