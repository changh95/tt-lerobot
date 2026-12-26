# SPDX-License-Identifier: Apache-2.0
"""PREFIX megakernel geometry for VLA-JEPA (Qwen3-VL-2B 28-layer LM -> cond [32, 2048])."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "mp_defs.hpp")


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
QK_EPI_TILES = 128
CB_LIMIT = 1408 * 1024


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
    qkvb: bool = False
    v0: int = 0
    nv: int = 0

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


def balance_columns(c: int, qkvb: bool = False) -> List[Column]:
    nh2 = split(NHH, c)
    load = [h * HD_T * D_T for h in nh2]
    if qkvb:
        nh = split(NQH + NKVH, c)
        qload = [h * (HD_T * D_T + QK_EPI_TILES) for h in nh]
        nv = [0] * c
        for _ in range(NKVH * HD_T):
            i = min(range(c), key=lambda i: (qload[i], i))
            nv[i] += 1
            qload[i] += D_T
    else:
        nh, nv = nh2, [0] * c
    nx, nf = [0] * c, [0] * c
    for size in sorted(split(D_T, c), reverse=True):
        i = min((i for i in range(c) if nx[i] == 0), key=lambda i: (load[i], i))
        nx[i] = size
        load[i] += size * (D_T + F_T)
    for size in sorted(split(F_T, c), reverse=True):
        i = min((i for i in range(c) if nf[i] == 0), key=lambda i: (load[i], i))
        nf[i] = size
        load[i] += size * 2 * D_T
    cols, h0, n0, f0, v0 = [], 0, 0, 0, 0
    for i in range(c):
        cols.append(Column(i, h0, nh[i], n0, nx[i], f0, nf[i], qkvb, v0, nv[i]))
        h0, n0, f0, v0 = h0 + nh[i], n0 + nx[i], f0 + nf[i], v0 + nv[i]
    assert (h0, n0, f0) == ((NQH + NKVH) if qkvb else NHH, D_T, F_T) and v0 == (NKVH * HD_T if qkvb else 0)
    assert max(nx) <= NX_MAX and max(nf) <= NF_MAX and max(nh) <= NH_MAX
    assert max(nf) <= GU_BLKS * GU_BLK and max(nv) <= HD_T
    return cols


@dataclass
class Geometry:
    gx: int
    gy: int
    m: int
    cols: List[Column]
    items: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    items27: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    rects: List[Tuple[int, int, int, int]] = field(default_factory=list)
    qkvb: bool = False
    gupk: bool = False
    kvg: bool = False

    def kv_producers(self, gi: int) -> int:
        assert self.qkvb
        nk = sum(1 for c in self.cols if c.h0 <= NQH + gi < c.h0 + c.nh)
        nv = sum(1 for c in self.cols if c.nv and c.v0 < HD_T * (gi + 1) and c.v0 + c.nv > HD_T * gi)
        return self.m * (nk + nv)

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
        return self.gx * self.m

    def layer_pages_total(self) -> int:
        return sum(c.layer_pages for c in self.cols)

    def page0(self, x: int) -> int:
        return sum(c.layer_pages for c in self.cols[:x])


def assign_items(cores: Sequence[int], heads: Sequence[int], rows: Sequence[int]) -> Dict[int, List[Tuple[int, int]]]:
    items = sorted(((h, r) for r in rows for h in heads), key=lambda it: (-(it[1] + 1), it[0]))
    load = {c: 0 for c in cores}
    out: Dict[int, List[Tuple[int, int]]] = {}
    for h, r in items:
        cands = [c for c in cores if len(out.get(c, [])) < 2]
        if not cands:
            raise ValueError("more than two attention items per core")
        i = min(cands, key=lambda c: (load[c], len(out.get(c, [])), c))
        out.setdefault(i, []).append((h, r))
        load[i] += r + 1
    return out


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


def build(gx: int, gy: int, m: int, qkvb: bool = False, gupk: bool = False, kvg: bool = False) -> Geometry:
    if not (2 <= m <= min(gy, M_MAX)):
        raise ValueError(f"{m} row tiles do not fit {gx}x{gy} (max {M_MAX})")
    g = Geometry(gx, gy, m, balance_columns(gx, qkvb), qkvb=qkvb, gupk=gupk, kvg=kvg)
    g.rects = group_rects(gx, gy)
    for gi in range(NKVH):
        cores = g.rect_cores(gi)
        g.items.update(assign_items(cores, (2 * gi, 2 * gi + 1), range(m)))
        c27 = sorted(cores, key=lambda c: (g.core(c)[1] == m - 1, -c))
        g.items27.update(assign_items(c27[:2], (2 * gi, 2 * gi + 1), [m - 1]))
    assert all(len(v) <= 2 for v in g.items.values())
    assert all(len(v) == 1 for v in g.items27.values())
    return g


@dataclass
class CB:
    cb_ids: Tuple[Tuple[int, str, int, bool], ...]
    total_bytes: int


def cb_table(slots: int, slim: bool = True) -> List[CB]:
    t = lambda i, f, n, u=False: CB(((i, f, T16 if f == "bf16" else T32, u),), n * (T16 if f == "bf16" else T32))
    if slim:
        return [
            CB(((CB_W, "bfp8", T8, False),), slots * PAGE_TILES * T8),
            CB(((CB_INX, "bf16", T16, False), (CB_O32, "fp32", T32, False)), D_T * T16),
            CB(((CB_INA, "bf16", T16, False), (CB_DP, "bf16", T16, False)), D_T * T16),
            CB(((CB_INF, "bfp8", T8, False), (CB_AKV, "bf16", T16, False), (CB_A32, "fp32", T32, True),
                (CB_AP, "fp32", T32, False), (CB_S16, "bf16", T16, False)), INF_CAP * T8),
            t(CB_X, "fp32", NX_MAX, True),
            t(CB_STAT, "fp32", C_MAX),
            t(CB_STO, "fp32", 1),
            t(CB_SQ, "fp32", 1),
            t(CB_ACC, "fp32", HD_T, True),
            t(CB_OUT, "bf16", OUT_CAP),
            t(CB_G, "fp32", 8, True),
            t(CB_TAB, "fp32", 8, True),
            t(CB_CONST, "bf16", N_CONST),
            t(CB_M, "bf16", 1),
            t(CB_MF, "fp32", 1, True),
            CB(((CB_SYNC, "raw", SYNC_BYTES, False),), SYNC_BYTES),
            t(CB_RS, "fp32", 1, True),
            CB(((CB_FO, "bfp8", T8, False),), 2 * GU_BLK * T8),
            t(CB_KK, "bf16", KV_TILES),
            t(CB_VV, "bf16", KV_TILES),
        ]
    return [
        CB(((CB_W, "bfp8", T8, False),), slots * PAGE_TILES * T8),
        t(CB_INX, "bf16", D_T),
        CB(((CB_INA, "bf16", T16, False), (CB_DP, "bf16", T16, False)), D_T * T16),
        CB(((CB_INF, "bfp8", T8, False), (CB_AKV, "bf16", T16, False), (CB_A32, "fp32", T32, True),
            (CB_AP, "fp32", T32, False)), INF_CAP * T8),
        t(CB_X, "fp32", NX_MAX, True),
        t(CB_STAT, "fp32", C_MAX),
        t(CB_STO, "fp32", 1),
        t(CB_SQ, "fp32", 1),
        t(CB_ACC, "fp32", HD_T, True),
        t(CB_OUT, "bf16", OUT_CAP),
        t(CB_G, "fp32", 8, True),
        t(CB_TAB, "fp32", 8, True),
        t(CB_CONST, "bf16", N_CONST),
        t(CB_M, "bf16", 1),
        t(CB_MF, "fp32", 1, True),
        CB(((CB_SYNC, "raw", SYNC_BYTES, False),), SYNC_BYTES),
        t(CB_O32, "fp32", NX_MAX),
        t(CB_S16, "bf16", M_MAX),
        t(CB_RS, "fp32", 1, True),
        CB(((CB_FO, "bfp8", T8, False),), GU_BLKS * GU_BLK * T8),
        t(CB_KK, "bf16", KV_TILES),
        t(CB_VV, "bf16", KV_TILES),
    ]


def cb_bytes(slots: int, slim: bool = True) -> int:
    return sum(c.total_bytes for c in cb_table(slots, slim))


def core_args(g: Geometry, noc: Callable[[Core], Core]) -> Dict[Core, List[int]]:
    out = {}
    for idx in range(g.n):
        x, y = g.core(idx)
        col = g.cols[x]
        a = [0] * N_RT_ARGS
        role = 0
        if y < g.m:
            role |= R_BAND
        if y == 0:
            role |= R_FEED
        if idx == g.hub_idx:
            role |= R_HUB
        a[A_IDX], a[A_ROLE], a[A_X], a[A_Y] = idx, role, x, y
        a[A_H0], a[A_NH], a[A_N0], a[A_NX], a[A_F0], a[A_NF] = col.h0, col.nh, col.n0, col.nx, col.f0, col.nf
        a[A_LPAD] = col.lpad
        its = g.items.get(idx, [])
        a[A_NIT] = len(its)
        for k, (h, r) in enumerate(its):
            a[A_IT0 + k] = h * 16 + r
        it27 = g.items27.get(idx, [])
        if it27:
            h, r = it27[0]
            a[A_IT27] = h * 16 + r + 1
        a[A_FX], a[A_FY] = noc((x, 0))
        a[A_COLY0] = noc((x, 1))[1]
        a[A_COLY1] = noc((x, g.m - 1))[1]
        a[A_ROWX0] = noc((0, y))[0]
        a[A_ROWX1] = noc((g.gx - 1, y))[0]
        for yy in range(min(g.gy, 10)):
            a[A_NOCY0 + yy] = noc((x, yy))[1]
        a[A_NP] = col.layer_pages
        a[A_P0] = g.page0(x)
        gi = g.group_of(idx)
        a[A_GRP] = gi
        a[A_KVR] = int(g.kv_reader(gi) == idx)
        x0, y0, x1, y1 = g.rects[gi]
        (a[A_GX0], a[A_GY0]), (a[A_GX1], a[A_GY1]) = noc((x0, y0)), noc((x1, y1))
        a[A_GN] = len(g.rect_cores(gi))
        a[A_V0], a[A_NV] = col.v0, col.nv
        if g.kvg and a[A_KVR]:
            a[A_GCNT] = g.kv_producers(gi)
        ot = col.op_tiles()
        a[A_SKIP27] = ot["o"] + ot["gu"] + ot["down"]
        out[(x, y)] = a
    return out


def rect_of(g: Geometry, noc: Callable[[Core], Core]) -> List[int]:
    x0, y0 = noc((0, 0))
    x1, y1 = noc((g.gx - 1, g.gy - 1))
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
