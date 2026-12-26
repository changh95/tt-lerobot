# SPDX-License-Identifier: Apache-2.0
"""GR00T-N1.7 Stage 1 (GR00T_VISION) geometry: 11x10 core map, column N splits, 64-pair attention schedule, CB table."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "gv_defs.hpp")
KDIR_LIBERO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels_libero")
DEFS_PATH_LIBERO = os.path.join(KDIR_LIBERO, "gv_defs.hpp")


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
D_LIB = _parse_defs(DEFS_PATH_LIBERO) if os.path.isfile(DEFS_PATH_LIBERO) else {}
globals().update(D)

Core = Tuple[int, int]
T8, T16, T32 = 1088, 2048, 4096
MERGE_AFTER = (5, 11, 17, 23)


def split(total: int, parts: int) -> List[int]:
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


@dataclass
class Column:
    x: int
    h0: int   # Q/K units [h0, h0+nh) in 0..31
    nh: int
    v0: int   # V units [v0, v0+nv) in 32..47
    nv: int
    n0: int
    nx: int
    fc0: int
    nfc: int
    mf0: int
    mnf: int
    m0: int
    nm: int

    @property
    def patch_tiles(self) -> int:
        return self.nx * PE_T

    @property
    def block_tiles(self) -> int:
        # QKV: (nh + nv) * HD_T * (D_T+1)
        # PROJ: nx * (D_T+1)
        # F_CHUNKS chunks of [FC1(nfc * (D_T+1)) + FC2(nx * F_CHUNK)] + final FC2 bias (nx)
        return (
            (self.nh + self.nv) * HD_T * (D_T + 1)
            + self.nx * (D_T + 1)
            + F_CHUNKS * (self.nfc * (D_T + 1) + self.nx * F_CHUNK)
            + self.nx
        )

    @property
    def mrg_tiles(self) -> int:
        return self.mnf * (MK_T + 1) + self.nm * (MK_T + 1)

    @staticmethod
    def _pages(t: int) -> int:
        return -(-t // PAGE_TILES)

    @property
    def patch_pages(self) -> int:
        return self._pages(self.patch_tiles)

    @property
    def block_pages(self) -> int:
        return self._pages(self.block_tiles)

    @property
    def mrg_pages(self) -> int:
        return self._pages(self.mrg_tiles)

    @property
    def ppad(self) -> int:
        return self.patch_pages * PAGE_TILES - self.patch_tiles

    @property
    def bpad(self) -> int:
        return self.block_pages * PAGE_TILES - self.block_tiles

    @property
    def mpad(self) -> int:
        return self.mrg_pages * PAGE_TILES - self.mrg_tiles


def balance_columns(c: int) -> List[Column]:
    # Exact minimax QKV partition: 7 cols of 4 Q/K (63.2k clk) + 4 cols of (1 Q/K + 4 V) (65.0k clk) = 32 Q/K + 16 V!
    if c == 11:
        nqk = [4, 4, 4, 4, 4, 4, 4, 1, 1, 1, 1]
        nv = [0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4]
    else:
        nqk = split(2 * NHEAD, c)
        nv = split(NHEAD, c)[::-1]
    load = [(nqk[i] + nv[i]) * HD_T * (D_T + 1) for i in range(c)]
    nx, mnf, nm = [0] * c, [0] * c, [0] * c
    nfc_sizes = split(F_CHUNK, c)
    for size in sorted(split(D_T, c), reverse=True):
        i = min((i for i in range(c) if nx[i] == 0), key=lambda i: (load[i], i))
        nx[i] = size
        load[i] += size * (D_T + 1 + F_T + 1)
    for size in sorted(split(F_T, c), reverse=True):
        i = min((i for i in range(c) if mnf[i] == 0), key=lambda i: (load[i], i))
        mnf[i] = size
    for size in sorted(split(MN_T, c), reverse=True):
        i = min((i for i in range(c) if nm[i] == 0), key=lambda i: (load[i], i))
        nm[i] = size
    cols = []
    h0, v0, n0, fc0, mf0, m0 = 0, 2 * NHEAD, 0, 0, 0, 0
    for i in range(c):
        cols.append(Column(i, h0, nqk[i], v0, nv[i], n0, nx[i], fc0, nfc_sizes[i], mf0, mnf[i], m0, nm[i]))
        h0 += nqk[i]
        v0 += nv[i]
        n0 += nx[i]
        fc0 += nfc_sizes[i]
        mf0 += mnf[i]
        m0 += nm[i]
    assert (h0, v0, n0, fc0, mf0, m0) == (2 * NHEAD, NHU, D_T, F_CHUNK, F_T, MN_T)
    assert max(nx) <= NX_MAX and max(nfc_sizes) <= NFC_MAX and max(mnf) <= NF_MAX and max(nm) <= NM_MAX
    return cols


@dataclass
class AttAssign:
    is_kvr: bool
    is_kvwait: bool
    p0: int
    t0: int
    n0i: int
    p1: int = 0
    t1: int = 0
    n1i: int = 0
    partner_idx: int = 0   # KVR: 1st receiver core idx; helper: c2 core idx for W_KVFREE(2)
    is_kvwait2: bool = False
    is_free2: bool = False
    partner2_idx: int = 0  # c2 in 5-core group: 2nd receiver core idx (c4)


@dataclass
class Geometry:
    gx: int
    gy: int
    cols: List[Column]
    att: Dict[int, AttAssign] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.gx * self.gy

    def core(self, idx: int) -> Core:
        return (idx % self.gx, idx // self.gx)

    @property
    def hub_idx(self) -> int:
        return self.n - 1

    def page0(self, x: int, kind: str) -> int:
        return sum(getattr(c, kind + "_pages") for c in self.cols[:x])

    def pages_total(self, kind: str) -> int:
        return sum(getattr(c, kind + "_pages") for c in self.cols)


def build_att_schedule(n_cores: int) -> Dict[int, AttAssign]:
    """Assign all 64 (image, head) pairs x 14 q-tiles = 896 items across n_cores (110 or 120):
      - Every pair read from DRAM EXACTLY ONCE by 1 R_KVR core!
      - Balanced 5-core 3-pair groups (9, 9, 8, 5+3=8, 5+3=8) + 2-core 1-pair groups (7, 7) -> MAX = 9 items/core!
        For n_cores=110: 18 5-core groups (90 cores, 54 pairs) + 10 2-core pairs (20 cores, 10 pairs) = 110 cores, 64 pairs!
    """
    n_pairs = N_IMG * NHEAD  # 64
    # Solve: 2*a + 5*b = n_cores and a + 3*b = n_pairs -> b = 2*n_pairs - n_cores, a = n_pairs - 3*b
    b = 2 * n_pairs - n_cores
    a = n_pairs - 3 * b
    assert a >= 0 and b >= 0 and 2 * a + 5 * b == n_cores and a + 3 * b == n_pairs, (n_cores, a, b)

    out: Dict[int, AttAssign] = {}
    c = 0
    p = 0
    # 2-core pairs (7 + 7 items)
    for _ in range(a):
        c0, c1 = c, c + 1
        out[c0] = AttAssign(True, False, p, 0, 7, partner_idx=c1)
        out[c1] = AttAssign(False, False, p, 7, 7, partner_idx=c0)
        c += 2
        p += 1
    # 5-core 3-pair groups: pa (9+5), pb (9+5), pc (8+3+3) -> max load = 9 items (zero 10-item cores!)
    for _ in range(b):
        c0, c1, c2, c3, c4 = c, c + 1, c + 2, c + 3, c + 4
        pa, pb, pc = p, p + 1, p + 2
        out[c0] = AttAssign(True, False, pa, 0, 9, partner_idx=c3)
        out[c1] = AttAssign(True, False, pb, 0, 9, partner_idx=c4)
        out[c2] = AttAssign(True, True, pc, 0, 8, partner_idx=c3, is_kvwait2=True, partner2_idx=c4)
        out[c3] = AttAssign(False, False, pa, 9, 5, pc, 8, 3, partner_idx=c2)
        out[c4] = AttAssign(False, False, pb, 9, 5, pc, 11, 3, partner_idx=c2, is_free2=True)
        c += 5
        p += 3
    assert c == n_cores and p == n_pairs

    # Verify exact coverage of all 64 x 14 = 896 (pair, t) items
    seen = set()
    for idx, asg in out.items():
        for k in range(asg.n0i):
            seen.add((asg.p0, asg.t0 + k))
        for k in range(asg.n1i):
            seen.add((asg.p1, asg.t1 + k))
    assert seen == {(pp, tt) for pp in range(n_pairs) for tt in range(IMG_T)}
    return out


def build(gx: int, gy: int) -> Geometry:
    if gx < 11 or gx > C_MAX or gy != 10:
        raise ValueError(f"GR00T_VISION requires (11..12) x 10 grid, got {gx}x{gy}")
    return Geometry(gx, gy, balance_columns(gx), build_att_schedule(gx * gy))


@dataclass
class CB:
    cb_ids: Tuple[Tuple[int, str, int, bool], ...]
    total_bytes: int


def cb_table(slots: int = 18) -> List[CB]:
    t = lambda i, f, n, u=False: CB(((i, f, T16 if f == "bf16" else T32, u),), n * (T16 if f == "bf16" else T32))
    return [
        CB(((CB_W, "bfp8", T8, False),), slots * PAGE_TILES * T8),
        CB(((CB_INX, "bfp8", T8, False), (CB_INA, "bfp8", T8, False), (CB_PIX, "bf16", T16, False)), INX_CAP * T8),
        CB(
            (
                (CB_INF, "bfp8", T8, False),
                (CB_AKV, "bf16", T16, False),
                (CB_S16, "bf16", T16, False),
                (CB_A32, "fp32", T32, True),
                (CB_AP, "bf16", T16, False),
                (CB_O32, "fp32", T32, True),
                (CB_O32F, "fp32", T32, False),
                (CB_PB, "fp32", T32, True),
                (CB_XDUMP, "fp32", T32, False),
            ),
            INF_CAP * T8,
        ),
        t(CB_X, "fp32", 2 * RB * NX_MAX, True),  # double-buffered fp32 residual (36 tiles = 147,456 B -> 0 copy in proj!)
        t(CB_TAB, "bf16", RB * 4),
        t(CB_STAT, "fp32", C_MAX),
        t(CB_TOT, "fp32", 1),
        t(CB_BAR, "bf16", 1),
        t(CB_STO, "fp32", 1),
        CB(((CB_MU, "fp32", T32, False), (CB_MU32, "fp32", T32, True)), 12 * T32),
        t(CB_LN, "bf16", LN_TILES),
        CB(((CB_OUT8, "bfp8", T8, False), (CB_OUT, "bf16", T16, False)), OUT_CAP * T16),
        CB(((CB_FO, "bfp8", T8, False),), 2 * FO_CAP * T8),
        t(CB_CONST, "bf16", N_CONST),
        t(CB_M, "bf16", 2),
        CB(((CB_SYNC, "raw", SYNC_BYTES, False),), SYNC_BYTES),
    ]


def cb_bytes(slots: int = 18) -> int:
    return sum(c.total_bytes for c in cb_table(slots))


def core_args(g: Geometry, noc: Callable[[Core], Core]) -> Dict[Core, List[int]]:
    out = {}
    for idx in range(g.n):
        x, y = g.core(idx)
        col = g.cols[x]
        asg = g.att[idx]
        a = [0] * N_RT_ARGS
        role = R_BAND
        if y == 0:
            role |= R_FEED
        if idx == g.hub_idx:
            role |= R_HUB
        if asg.is_kvr:
            role |= R_KVR
        if asg.is_kvwait:
            role |= R_KVWAIT
        if asg.is_kvwait2:
            role |= R_KVWAIT2
        if asg.is_free2:
            role |= R_FREE2
        row0 = 6 * y if y < 6 else 36 + 5 * (y - 6)
        nr = 6 if y < 6 else 5
        mr0 = 2 * y if y < 4 else 8 + (y - 4)
        nmr = 2 if y < 4 else 1

        a[A_IDX], a[A_ROLE], a[A_X], a[A_Y] = idx, role, x, y
        a[A_ROW0], a[A_NR], a[A_MR0], a[A_NMR] = row0, nr, mr0, nmr
        a[A_H0], a[A_NH], a[A_N0], a[A_NX] = col.h0, col.nh, col.n0, col.nx
        a[A_FC0], a[A_NFC] = col.fc0, col.nfc
        a[A_MF0], a[A_MNF], a[A_M0], a[A_NM] = col.mf0, col.mnf, col.m0, col.nm
        a[A_PPAD], a[A_BPAD], a[A_MPAD] = col.ppad, col.bpad, col.mpad
        a[A_P0], a[A_T0], a[A_N0I] = asg.p0, asg.t0, asg.n0i
        a[A_P1], a[A_T1], a[A_N1I] = asg.p1, asg.t1, asg.n1i
        a[A_DSTX], a[A_DSTY] = noc(g.core(asg.partner_idx))
        a[A_FX], a[A_FY] = noc((x, 0))
        a[A_COLY0] = noc((x, 1))[1]
        a[A_COLY1] = noc((x, NB - 1))[1]
        a[A_ROWX0] = noc((0, y))[0]
        a[A_ROWX1] = noc((g.gx - 1, y))[0]
        for yy in range(NB):
            a[A_NOCY0 + yy] = noc((x, yy))[1]
        a[A_P0E], a[A_NPE] = g.page0(x, "patch"), col.patch_pages
        a[A_P0B], a[A_NPB] = g.page0(x, "block"), col.block_pages
        a[A_P0M], a[A_NPM] = g.page0(x, "mrg"), col.mrg_pages
        a[A_DSTX2], a[A_DSTY2] = noc(g.core(asg.partner2_idx))
        a[A_V0], a[A_NV] = col.v0, col.nv
        out[(x, y)] = a
    return out


def rect_of(g: Geometry, noc: Callable[[Core], Core]) -> List[int]:
    x0, y0 = noc((0, 0))
    x1, y1 = noc((g.gx - 1, g.gy - 1))
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


# ----------------------------------------------------------------------------------------------------
# LIBERO-Sim Vision Geometry (N_IMG=2, IMG_T=8, MT=16, NB=8, RB=2, MM_T=4, 32 pairs across 110 cores)
# ----------------------------------------------------------------------------------------------------


@dataclass
class AttAssignLibero:
    is_kvr: bool
    p0: int
    t0: int
    n0i: int
    peers: Tuple[int, ...] = ()


def build_att_schedule_libero(n_cores: int) -> Dict[int, AttAssignLibero]:
    dl = D_LIB
    n_pairs = dl["N_IMG"] * dl["NHEAD"]  # 32
    img_t = dl["IMG_T"]  # 8
    counts = split(n_cores, n_pairs)
    assert max(counts) - 1 <= dl["MAX_KV_PEERS"]
    out: Dict[int, AttAssignLibero] = {}
    cursor = 0
    for p in range(n_pairs):
        k = counts[p]
        group = list(range(cursor, cursor + k))
        cursor += k
        q_splits = split(img_t, k)
        t0 = 0
        reader = group[0]
        peers = tuple(group[1:])
        for ci, cidx in enumerate(group):
            out[cidx] = AttAssignLibero(
                is_kvr=(cidx == reader),
                p0=p,
                t0=t0,
                n0i=q_splits[ci],
                peers=peers if cidx == reader else (),
            )
            t0 += q_splits[ci]
        assert t0 == img_t
    assert cursor == n_cores
    return out


def build_libero(gx: int, gy: int) -> Geometry:
    if gx < 11 or gx > C_MAX or gy != 10:
        raise ValueError(f"GR00T_VISION (libero_sim) requires (11..12) x 10 grid, got {gx}x{gy}")
    g = Geometry(gx, gy, balance_columns(gx))
    g.att = build_att_schedule_libero(gx * gy)  # type: ignore[assignment]
    return g


def cb_table_libero(slots: int = 23) -> List[CB]:
    dl = D_LIB
    t = lambda i, f, n, u=False: CB(((i, f, T16 if f == "bf16" else T32, u),), n * (T16 if f == "bf16" else T32))
    return [
        CB(((dl["CB_W"], "bfp8", T8, False),), slots * dl["PAGE_TILES"] * T8),
        CB(((dl["CB_INX"], "bfp8", T8, False), (dl["CB_INA"], "bfp8", T8, False), (dl["CB_PIX"], "bf16", T16, False)), dl["INX_CAP"] * T8),
        CB(
            (
                (dl["CB_INF"], "bfp8", T8, False),
                (dl["CB_AKV"], "bf16", T16, False),
                (dl["CB_S16"], "bf16", T16, False),
                (dl["CB_A32"], "fp32", T32, True),
                (dl["CB_AP"], "bf16", T16, False),
                (dl["CB_O32"], "fp32", T32, True),
                (dl["CB_O32F"], "fp32", T32, False),
                (dl["CB_PB"], "fp32", T32, True),
                (dl["CB_XDUMP"], "fp32", T32, False),
            ),
            dl["INF_CAP"] * T8,
        ),
        t(dl["CB_X"], "fp32", 2 * dl["RB"] * dl["NX_MAX"], True),
        t(dl["CB_TAB"], "bf16", dl["RB"] * 4),
        t(dl["CB_STAT"], "fp32", dl["C_MAX"]),
        t(dl["CB_TOT"], "fp32", 1),
        t(dl["CB_BAR"], "bf16", 1),
        t(dl["CB_STO"], "fp32", 1),
        CB(((dl["CB_MU"], "fp32", T32, False), (dl["CB_MU32"], "fp32", T32, True)), 4 * T32),
        t(dl["CB_LN"], "bf16", dl["LN_TILES"]),
        CB(((dl["CB_OUT8"], "bfp8", T8, False), (dl["CB_OUT"], "bf16", T16, False)), dl["OUT_CAP"] * T16),
        CB(((dl["CB_FO"], "bfp8", T8, False),), 2 * dl["FO_CAP"] * T8),
        t(dl["CB_CONST"], "bf16", dl["N_CONST"]),
        t(dl["CB_M"], "bf16", 2),
        CB(((dl["CB_SYNC"], "raw", dl["SYNC_BYTES"], False),), dl["SYNC_BYTES"]),
    ]


def cb_bytes_libero(slots: int = 23) -> int:
    return sum(c.total_bytes for c in cb_table_libero(slots))


def core_args_libero(g: Geometry, noc: Callable[[Core], Core]) -> Dict[Core, List[int]]:
    dl = D_LIB
    nb = dl["NB"]
    out: Dict[Core, List[int]] = {}
    for idx in range(g.n):
        x, y = g.core(idx)
        col = g.cols[x]
        asg: AttAssignLibero = g.att[idx]  # type: ignore[assignment]
        a = [0] * dl["N_RT_ARGS"]
        role = 0
        if y < nb:
            role |= dl["R_BAND"]
        if y == 0:
            role |= dl["R_FEED"]
        if idx == g.hub_idx:
            role |= dl["R_HUB"]
        if asg.is_kvr:
            role |= dl["R_KVR"]
        row0 = 2 * y if y < nb else 0
        nr = 2 if y < nb else 0
        mr0 = y if y < dl["MM_T"] else 0
        nmr = 1 if y < nb else 0

        a[dl["A_IDX"]], a[dl["A_ROLE"]], a[dl["A_X"]], a[dl["A_Y"]] = idx, role, x, y
        a[dl["A_ROW0"]], a[dl["A_NR"]], a[dl["A_MR0"]], a[dl["A_NMR"]] = row0, nr, mr0, nmr
        a[dl["A_H0"]], a[dl["A_NH"]], a[dl["A_N0"]], a[dl["A_NX"]] = col.h0, col.nh, col.n0, col.nx
        a[dl["A_FC0"]], a[dl["A_NFC"]] = col.fc0, col.nfc
        a[dl["A_MF0"]], a[dl["A_MNF"]], a[dl["A_M0"]], a[dl["A_NM"]] = col.mf0, col.mnf, col.m0, col.nm
        a[dl["A_PPAD"]], a[dl["A_BPAD"]], a[dl["A_MPAD"]] = col.ppad, col.bpad, col.mpad
        a[dl["A_P0"]], a[dl["A_T0"]], a[dl["A_N0I"]] = asg.p0, asg.t0, asg.n0i
        a[dl["A_NKVP"]] = len(asg.peers)
        for pi, pidx in enumerate(asg.peers):
            px, py = noc(g.core(pidx))
            a[dl["A_KVPX0"] + pi] = px
            a[dl["A_KVPY0"] + pi] = py
        a[dl["A_FX"]], a[dl["A_FY"]] = noc((x, 0))
        a[dl["A_COLY0"]] = noc((x, 1))[1]
        a[dl["A_COLY1"]] = noc((x, nb - 1))[1]
        a[dl["A_ROWX0"]] = noc((0, y))[0]
        a[dl["A_ROWX1"]] = noc((g.gx - 1, y))[0]
        for yy in range(nb):
            a[dl["A_NOCY0"] + yy] = noc((x, yy))[1]
        a[dl["A_P0E"]], a[dl["A_NPE"]] = g.page0(x, "patch"), col.patch_pages
        a[dl["A_P0B"]], a[dl["A_NPB"]] = g.page0(x, "block"), col.block_pages
        a[dl["A_P0M"]], a[dl["A_NPM"]] = g.page0(x, "mrg"), col.mrg_pages
        a[dl["A_V0"]], a[dl["A_NV"]] = col.v0, col.nv
        out[(x, y)] = a
    return out
