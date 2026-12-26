# SPDX-License-Identifier: Apache-2.0
"""Geometry, 32-head attention partitioning, and L1 CB table for GR00T-N1.7 Stage 2B (GR00T_ADAPTER)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "ga_defs.hpp")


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
KV_IMG_HEAD_T = 2 * IMG_M * HD_T
KV_IMG_BLK_T = NHEAD * KV_IMG_HEAD_T
KV_TXT_HEAD_T = 2 * TXT_M * HD_T
KV_TXT_BLK_T = NHEAD * KV_TXT_HEAD_T

Core = Tuple[int, int]
T8, T16, T32 = 1088, 2048, 4096
CB_LIMIT = 1380 * 1024


def split(total: int, parts: int) -> List[int]:
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


def _even_bias_tiles(k_tiles: int, n_cols: int, has_bias: bool = True) -> int:
    """Exact tile count of pair-streamed [K, n_cols] with optional bias/ext (+1 pad on odd single col to keep even!)."""
    pairs = n_cols // 2
    rem = n_cols & 1
    per_pair = k_tiles * 2 + (2 if has_bias else 0)
    per_rem = k_tiles + (2 if has_bias else 0)  # 1 bias/ext + 1 pad when has_bias -> always even!
    return pairs * per_pair + rem * per_rem


@dataclass
class Column:
    x: int
    h0: int
    nh: int
    n0: int
    nx: int
    fc0: int
    nfc: int
    kv0: int
    nkv: int

    def block_tiles(self) -> int:
        # QKV: nh * (64*2 + 2)
        t_qkv = self.nh * (D_T * HD_T + HD_T)
        # O_proj: pair-streamed [64, nx] + bias
        t_o = _even_bias_tiles(D_T, self.nx, True)
        # 2 chunks of FF1 ([64, nfc] + ext) -> FF2 ([128, nx] + bias on last chunk)
        t_ff1 = _even_bias_tiles(D_T, self.nfc, True)
        t_ff2_0 = _even_bias_tiles(F_CHUNK, self.nx, False)
        t_ff2_1 = _even_bias_tiles(F_CHUNK, self.nx, True)
        return t_qkv + t_o + F_CHUNKS * t_ff1 + t_ff2_0 + t_ff2_1

    def kv_tiles(self) -> int:
        # Cross-KV projection: pair-streamed [64, nkv] + bias
        return _even_bias_tiles(D_T, self.nkv, True)

    @property
    def block_pages(self) -> int:
        return -(-self.block_tiles() // PAGE_TILES)

    @property
    def bpad(self) -> int:
        return self.block_pages * PAGE_TILES - self.block_tiles()

    @property
    def kv_pages(self) -> int:
        return -(-self.kv_tiles() // PAGE_TILES)

    @property
    def kpad(self) -> int:
        return self.kv_pages * PAGE_TILES - self.kv_tiles()


def balance_columns(c: int) -> List[Column]:
    nh = split(NHU, c)
    nx = split(D_T, c)
    nfc = split(F_CHUNK, c)
    nkv = split(2 * D_T, c)
    # Assign heavier nx/nfc/nkv onto lighter QKV columns for tight balance
    order = sorted(range(c), key=lambda i: (nh[i], i))
    nx_s = sorted(nx, reverse=True)
    nfc_s = sorted(nfc, reverse=True)
    nkv_s = sorted(nkv, reverse=True)
    nx_a, nfc_a, nkv_a = [0] * c, [0] * c, [0] * c
    for rank, col_i in enumerate(order):
        nx_a[col_i] = nx_s[rank]
        nfc_a[col_i] = nfc_s[rank]
        nkv_a[col_i] = nkv_s[rank]
    cols, h0, n0, fc0, kv0 = [], 0, 0, 0, 0
    for i in range(c):
        cols.append(Column(i, h0, nh[i], n0, nx_a[i], fc0, nfc_a[i], kv0, nkv_a[i]))
        h0 += nh[i]
        n0 += nx_a[i]
        fc0 += nfc_a[i]
        kv0 += nkv_a[i]
    assert (h0, n0, fc0, kv0) == (NHU, D_T, F_CHUNK, 2 * D_T)
    assert max(nx_a) <= NX_MAX and max(nfc_a) <= NFC_MAX and max(nh) <= NH_MAX and max(nkv_a) <= NKVC_MAX
    return cols


@dataclass
class AttAssign:
    head: int
    t0: int
    nit: int
    is_reader: bool
    peers: Tuple[int, ...] = ()


@dataclass
class Geometry:
    gx: int
    gy: int
    cols: List[Column]
    att: Dict[int, AttAssign] = field(default_factory=dict)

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

    def pages_total(self, kind: str) -> int:
        attr = "block_pages" if kind == "block" else "kv_pages"
        return sum(getattr(c, attr) for c in self.cols)

    def page0(self, kind: str, x: int) -> int:
        attr = "block_pages" if kind == "block" else "kv_pages"
        return sum(getattr(c, attr) for c in self.cols[:x])


def build(gx: int, gy: int) -> Geometry:
    if gy < NB:
        raise ValueError(f"GR00T_ADAPTER needs gy >= {NB}, got {gx}x{gy}")
    n = gx * gy
    if n < NHEAD:
        raise ValueError(f"Need at least {NHEAD} cores, got {n}")
    g = Geometry(gx, gy, balance_columns(gx))
    # Partition all n cores across 32 heads: e.g. 110 cores -> 14 heads x 4 cores + 18 heads x 3 cores!
    counts = split(n, NHEAD)
    assert max(counts) - 1 <= MAX_KV_PEERS
    cursor = 0
    for h in range(NHEAD):
        k = counts[h]
        group = list(range(cursor, cursor + k))
        cursor += k
        q_splits = split(MT, k)
        assert max(q_splits) <= MAX_ATT_IT
        t0 = 0
        reader = group[0]
        peers = tuple(group[1:])
        for ci, cidx in enumerate(group):
            g.att[cidx] = AttAssign(
                head=h,
                t0=t0,
                nit=q_splits[ci],
                is_reader=(cidx == reader),
                peers=peers if cidx == reader else (),
            )
            t0 += q_splits[ci]
        assert t0 == MT
    assert cursor == n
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
                (CB_GATH, "bf16", T16, False),
                (CB_O32, "fp32", T32, False),
            ),
            INX_CAP * T8,
        ),
        CB(
            (
                (CB_INF, "bfp8", T8, False),
                (CB_AKV, "bf16", T16, False),
                (CB_S16, "bf16", T16, False),
                (CB_AP, "bf16", T16, False),
                (CB_A32, "fp32", T32, True),
            ),
            INF_CAP * T8,
        ),
        t(CB_X, "fp32", 2 * RB * NX_MAX, True),
        t(CB_STAT, "fp32", C_MAX),
        t(CB_TOT, "fp32", 1),
        t(CB_STO, "fp32", 1),
        t(CB_O32F, "fp32", 4),
        CB(((CB_MU, "fp32", T32, False), (CB_MU32, "fp32", T32, True)), 4 * T32),
        t(CB_EXT, "bf16", RB),
        CB(((CB_OUT, "bf16", T16, False), (CB_OUT8, "bfp8", T8, False)), OUT_CAP * T16),
        CB(((CB_FO, "bfp8", T8, False),), 2 * FO_CAP * T8),
        t(CB_CONST, "bf16", N_CONST),
        t(CB_VLLN, "fp32", 12, True),
        t(CB_MSK, "bf16", MT),
        t(CB_M, "bf16", 1),
        t(CB_BAR, "bf16", 1),
        CB(((CB_SYNC, "raw", SYNC_BYTES, False),), SYNC_BYTES),
    ]


def cb_bytes(slots: int) -> int:
    return sum(c.total_bytes for c in cb_table(slots))


def core_args(g: Geometry, noc: Callable[[Core], Core], img_v0: Sequence[int]) -> Dict[Core, List[int]]:
    img_m = len(img_v0)
    assert img_m % 2 == 0 and img_m >= 2
    img_bands = img_m // 2
    out: Dict[Core, List[int]] = {}
    for idx in range(g.n):
        x, y = g.core(idx)
        col = g.cols[x]
        aa = g.att[idx]
        a = [0] * N_RT_ARGS
        role = 0
        if y < NB:
            role |= R_BAND
        if y == 0:
            role |= R_FEED
        if idx == g.hub_idx:
            role |= R_HUB
        if aa.is_reader:
            role |= R_KVR
        a[A_IDX], a[A_ROLE], a[A_X], a[A_Y] = idx, role, x, y
        a[A_H0], a[A_NH] = col.h0, col.nh
        a[A_N0], a[A_NX] = col.n0, col.nx
        a[A_FC0], a[A_NFC] = col.fc0, col.nfc
        a[A_KV0], a[A_NKV] = col.kv0, col.nkv
        a[A_BPAD], a[A_KPAD] = col.bpad, col.kpad
        a[A_AHEAD], a[A_AT0], a[A_ANIT] = aa.head, aa.t0, aa.nit
        a[A_NKVP] = len(aa.peers)
        for pi, pidx in enumerate(aa.peers):
            px, py = noc(g.core(pidx))
            a[A_KVPX0 + pi] = px
            a[A_KVPY0 + pi] = py
        if y < img_bands:
            a[A_IV0_R0] = int(img_v0[2 * y])
            a[A_IV0_R1] = int(img_v0[2 * y + 1])
        else:
            a[A_IV0_R0] = int(img_v0[0])
            a[A_IV0_R1] = int(img_v0[1])
        a[A_FX], a[A_FY] = noc((x, 0))
        a[A_COLY0] = noc((x, 1))[1]
        a[A_COLY1] = noc((x, NB - 1))[1]
        a[A_ROWX0] = noc((0, y))[0]
        a[A_ROWX1] = noc((g.gx - 1, y))[0]
        for yy in range(NB):
            a[A_NOCY0 + yy] = noc((x, yy))[1]
        a[A_P0B], a[A_NPB] = g.page0("block", x), col.block_pages
        a[A_P0K], a[A_NPK] = g.page0("kv", x), col.kv_pages
        out[(x, y)] = a
    return out


def rect_of(g: Geometry, noc: Callable[[Core], Core]) -> List[int]:
    x0, y0 = noc((0, 0))
    x1, y1 = noc((g.gx - 1, g.gy - 1))
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
