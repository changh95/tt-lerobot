# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Geometry of Stage 3A (FINEART_EXPERT): 18L Gemma-300M AdaRMS denoising loop (pure Python, ZERO UMD)."""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

TILE = 32
TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "fp32": 4096}
KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_exp")
DEFS_PATH = os.path.join(KDIR, "mk_defs.hpp")

GRID = (11, 10)
H0 = (10, 9)
H1 = (10, 8)
KL = (8, 4)
N_BANKS = 8
DST_PASS_TILES = 7
MAX_CHT = 2 * DST_PASS_TILES


def parse_defs(path: str = DEFS_PATH) -> Dict[str, int]:
    out: Dict[str, int] = {}
    pat = re.compile(r"^\s*constexpr\s+uint32_t\s+([A-Z_0-9]+)\s*=\s*([0-9]+)\s*;")
    with open(path) as f:
        for line in f:
            m = pat.match(line)
            if m:
                if m.group(1) in out:
                    raise ValueError(f"mk_defs.hpp defines {m.group(1)} twice")
                out[m.group(1)] = int(m.group(2))
    return out


DEFS = parse_defs()
globals().update(DEFS)


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


@dataclass(frozen=True)
class Shape:
    name: str
    prefix_len: int
    suffix_rows: int
    chunk_tiles: int
    ring_layers: int = 1

    @property
    def rt(self) -> int:
        return self.suffix_rows // TILE

    @property
    def pt(self) -> int:
        return self.prefix_len // TILE

    @property
    def nkt(self) -> int:
        return self.pt + self.rt

    @property
    def nch(self) -> int:
        return self.nkt // self.chunk_tiles

    @property
    def row_loop(self) -> bool:
        return self.nch * self.rt > GRID[1]

    @property
    def nu(self) -> int:
        return self.nch if self.row_loop else self.nch * self.rt

    @property
    def unit_rows(self) -> int:
        return self.rt if self.row_loop else 1

    def check(self) -> None:
        if self.prefix_len % TILE or self.suffix_rows % TILE:
            raise ValueError(f"{self.name}: P and S must be tile multiples")
        if self.nkt % self.chunk_tiles:
            raise ValueError(f"{self.name}: {self.nkt} key tiles do not split into chunks of {self.chunk_tiles}")
        if self.nu > GRID[1]:
            raise ValueError(f"{self.name}: {self.nu} units exceed {GRID[1]} grid rows")
        if self.chunk_tiles > MAX_CHT:
            raise ValueError(f"chunk_tiles={self.chunk_tiles} > {MAX_CHT}")
        if self.nch > 6:
            raise ValueError(f"nch={self.nch} > 6")
        if self.rt not in (1, 2):
            raise ValueError("RT must be 1 or 2")
        if (self.nch - 1) * self.chunk_tiles > self.pt:
            raise ValueError("suffix key tiles fall outside the last chunk")
        if self.ring_layers not in (1, 2):
            raise ValueError("ring_layers must be 1 or 2")


def chunking(prefix_tiles: int, suffix_rows: int) -> Tuple[int, int]:
    rt = suffix_rows // TILE
    need = prefix_tiles + rt
    for cht in range(max(1, rt), MAX_CHT + 1):
        for nch in range(1, 7):
            if nch * rt <= GRID[1] and nch * cht >= need:
                return cht, nch
    for cht in range(max(1, rt), 8):
        for nch in range(1, 7):
            if nch <= GRID[1] and nch * cht >= need:
                return cht, nch
    raise ValueError(f"no expert chunking for {prefix_tiles} prefix key tiles and {suffix_rows} suffix rows")


def expert_shape(name: str, prefix_tiles: int, suffix_rows: int) -> Shape:
    cht, nch = chunking(prefix_tiles, suffix_rows)
    s = Shape(name, prefix_len=(nch * cht - suffix_rows // TILE) * TILE, suffix_rows=suffix_rows, chunk_tiles=cht)
    s.check()
    return s


@dataclass
class CoreRole:
    xy: Tuple[int, int]
    bits: int = 0
    pair_kind: int = 0
    pair_j: int = 0
    head: int = 0
    unit_r: int = 0
    unit_kc: int = 0
    owner_n: int = 0
    mlp_kg: int = 0
    mlp_ng: int = 0

    def has(self, bit: int) -> bool:
        return bool(self.bits & bit)


def owner_xy(n: int) -> Tuple[int, int]:
    return (n // 4, 4 + n % 4)


def build_roles(shape: Shape) -> Dict[Tuple[int, int], CoreRole]:
    roles = {(x, y): CoreRole((x, y)) for x in range(GRID[0]) for y in range(GRID[1])}
    rt = shape.rt
    for x in range(10):
        for y in range(4):
            c = roles[(x, y)]
            c.bits |= R_PAIR | R_XRECV  # noqa: F821
            c.pair_kind = PK_Q if x < 8 else (PK_K if x == 8 else PK_V)  # noqa: F821
            c.pair_j = y
            c.head = x if x < 8 else 0
    for h in range(NH):  # noqa: F821
        for kc in range(shape.nch):
            for r in range(rt // shape.unit_rows):
                c = roles[(h, kc * (rt // shape.unit_rows) + r)]
                c.bits |= R_UNIT  # noqa: F821
                c.head, c.unit_r, c.unit_kc = h, r, kc
                if kc == 0:
                    c.bits |= R_MERGER  # noqa: F821
                if kc == shape.nch - 1:
                    c.bits |= R_LASTCH  # noqa: F821
        roles[(h, 0)].bits |= R_QLEAD  # noqa: F821
    roles[KL].bits |= R_KL  # noqa: F821
    for n in range(D_T):  # noqa: F821
        c = roles[owner_xy(n)]
        c.bits |= R_OWNER  # noqa: F821
        c.owner_n = n
    for kg in range(8):
        for ng in range(8):
            c = roles[(ng, kg)]
            c.bits |= R_MLP  # noqa: F821
            c.mlp_kg, c.mlp_ng = kg, ng
        roles[(0, kg)].bits |= R_ROWLEAD  # noqa: F821
    roles[H0].bits |= R_H0  # noqa: F821
    roles[H1].bits |= R_H1  # noqa: F821
    return roles


def qkv_col(kind: int, head: int, d: int) -> int:
    if kind == PK_Q:  # noqa: F821
        return head * DH_T + d  # noqa: F821
    return NH * DH_T + (0 if kind == PK_K else DH_T) + d  # noqa: F821


def mlp_hcols(kg: int, ng: int) -> Tuple[int, int]:
    base = kg * 16 + 2 * ng
    return base, base + 1


def unit_chunk(shape: Shape, kc: int) -> Tuple[int, int]:
    kt0 = kc * shape.chunk_tiles
    npre = max(0, min(shape.chunk_tiles, shape.pt - kt0))
    return kt0, npre


@dataclass(frozen=True)
class CBSpec:
    cb_id: int
    name: str
    fmt: str
    pages: int
    page_bytes: int
    fp32_unpack: bool = False

    @property
    def total_bytes(self) -> int:
        return self.pages * self.page_bytes


def cb_table(shape: Shape) -> List[CBSpec]:
    rt, cht, nch = shape.rt, shape.chunk_tiles, shape.nch
    b16, b8, f32 = TILE_BYTES["bf16"], TILE_BYTES["bfp8"], TILE_BYTES["fp32"]
    t = [
        CBSpec(CB_IN0, "in0", "bf16", 64 * rt, b16),  # noqa: F821
        CBSpec(CB_W8, "w8", "bfp8", shape.ring_layers * W8_PAGES * PAGE_TILES, b8),  # noqa: F821
        CBSpec(CB_W16, "w16", "bf16", W16_PAGES * PAGE_TILES, b16),  # noqa: F821
        CBSpec(CB_WC, "wc", "bf16", WC_PAGES * PAGE_TILES, b16),  # noqa: F821
        CBSpec(CB_RTOK, "rtok", "bf16", 1, 32),  # noqa: F821
        CBSpec(CB_QKVO, "qkvo", "bf16", 2 * rt, b16),  # noqa: F821
        CBSpec(CB_TAB, "tab", "bf16", 4 * rt, b16),  # noqa: F821
        CBSpec(CB_Q, "q", "bf16", DH_T * rt, b16),  # noqa: F821
        CBSpec(CB_KSV, "ksv", "bf16", 2 * DH_T * rt, b16),  # noqa: F821
        CBSpec(CB_KV, "kv", "bfp8", 2 * cht * DH_T, b8),  # noqa: F821
        CBSpec(CB_MASK, "mask", "bf16", cht, b16),  # noqa: F821
        CBSpec(CB_S, "s", "bf16", cht, b16),  # noqa: F821
        CBSpec(CB_M, "m", "bf16", 1, b16),  # noqa: F821
        CBSpec(CB_MF, "mf", "bf16", 1, b16),  # noqa: F821
        CBSpec(CB_L, "l", "fp32", 1, f32, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_OP, "op", "bf16", DH_T, b16),  # noqa: F821
        CBSpec(CB_PART, "part", "bf16", DH_T * (nch - 1), b16),  # noqa: F821
        CBSpec(CB_PM, "pm", "bf16", nch - 1, b16),  # noqa: F821
        CBSpec(CB_PL, "pl", "fp32", nch - 1, f32, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_D, "d", "fp32", nch, f32),  # noqa: F821
        CBSpec(CB_CTXO, "ctxo", "bf16", DH_T, b16),  # noqa: F821
        CBSpec(CB_XRES, "xres", "fp32", rt, f32, fp32_unpack=True),  # noqa: F821
        CBSpec(CB_XS, "xs", "bf16", rt, b16),  # noqa: F821
        CBSpec(CB_H, "h", "bf16", 2 * rt, b16),  # noqa: F821
        CBSpec(CB_HG, "hg", "bf16", 16 * rt, b16),  # noqa: F821
        CBSpec(CB_DP, "dp", "bf16", 4 * rt, b16),  # noqa: F821
        CBSpec(CB_RED, "red", "bf16", 8 * rt, b16),  # noqa: F821
        CBSpec(CB_CONST, "const", "bf16", 4, b16),  # noqa: F821
        CBSpec(CB_SCR, "scr", "fp32", 2, f32),  # noqa: F821
        CBSpec(CB_SCR16, "scr16", "bf16", rt, b16),  # noqa: F821
        CBSpec(CB_ROUT, "rout", "bf16", rt, b16),  # noqa: F821
        CBSpec(CB_SYNC, "sync", "raw", 1, N_SYNC * SYNC_STRIDE),  # noqa: F821
    ]
    assert sorted(c.cb_id for c in t) == list(range(N_CBS))  # noqa: F821
    return t


def cb_union_bytes(shape: Shape) -> int:
    return sum(c.total_bytes for c in cb_table(shape))


def core_streams(role: CoreRole, shape: Shape) -> Dict[str, List[Tuple[str, int]]]:
    w8: List[Tuple[str, int]] = []
    w16: List[Tuple[str, int]] = []
    wc: List[Tuple[str, int]] = []
    if role.has(R_H0):  # noqa: F821
        return {"w8": [], "w16": [("w_in", 4), ("w_out", 4), ("c_out", 1)], "wc": [("b_in", 4)]}
    if role.has(R_PAIR):  # noqa: F821
        w8.append(("qkv", 8))
    if role.has(R_OWNER):  # noqa: F821
        w8.append(("wo", 8))
    if role.has(R_MLP):  # noqa: F821
        w8.append(("ug", 16))
        w8.append(("wd", 8))
    if role.has(R_PAIR) or role.has(R_MLP) or role.has(R_OWNER):  # noqa: F821
        wc.append(("const", 1))
    return {"w8": w8, "w16": w16, "wc": wc}


def pages_per_step(role: CoreRole, shape: Shape) -> Dict[str, int]:
    st = core_streams(role, shape)
    if role.has(R_H0):  # noqa: F821
        return {k: sum(p for _, p in v) for k, v in st.items()}
    has_wc = bool(st["wc"])
    return {
        "w8": N_LAYERS * sum(p for _, p in st["w8"]),  # noqa: F821
        "w16": N_LAYERS * sum(p for _, p in st["w16"]),  # noqa: F821
        "wc": -(-N_LAYERS // 4) if has_wc else 0,  # noqa: F821
    }


@dataclass
class BankPlan:
    bank: Dict[Tuple[int, int], int] = field(default_factory=dict)
    off8: Dict[Tuple[int, int], int] = field(default_factory=dict)
    off16: Dict[Tuple[int, int], int] = field(default_factory=dict)
    offc: Dict[Tuple[int, int], int] = field(default_factory=dict)
    pages: Dict[Tuple[int, int], Dict[str, int]] = field(default_factory=dict)
    tiles8_per_bank: int = 0
    tiles16_per_bank: int = 0


def plan_banks(shape: Shape) -> BankPlan:
    roles = build_roles(shape)
    plan = BankPlan()
    items = []
    for xy, r in roles.items():
        p = pages_per_step(r, shape)
        if sum(p.values()) == 0:
            continue
        wc_tiles = p["wc"] * PAGE_TILES if r.has(R_H0) else p["wc"]  # noqa: F821
        b = p["w8"] * PAGE_TILES * TILE_BYTES["bfp8"] + (p["w16"] * PAGE_TILES + wc_tiles) * TILE_BYTES["bf16"]  # noqa: F821
        items.append((b, xy, p, wc_tiles))
    items.sort(key=lambda t: (-t[0], t[1]))
    load = [0] * N_BANKS
    t8 = [0] * N_BANKS
    t16 = [0] * N_BANKS
    for b, xy, p, wc_tiles in items:
        bank = min(range(N_BANKS), key=lambda i: (load[i], i))
        load[bank] += b
        plan.bank[xy] = bank
        plan.pages[xy] = p
        plan.off8[xy] = t8[bank] * TILE_BYTES["bfp8"]
        t8[bank] += p["w8"] * PAGE_TILES  # noqa: F821
        plan.off16[xy] = t16[bank] * TILE_BYTES["bf16"]
        t16[bank] += p["w16"] * PAGE_TILES  # noqa: F821
        plan.offc[xy] = t16[bank] * TILE_BYTES["bf16"]
        t16[bank] += wc_tiles
    plan.tiles8_per_bank = max(t8)
    plan.tiles16_per_bank = max(t16)
    return plan


MAX_HORIZON = 64


def megakernel_refusal(num_steps: int, horizon: int = 1) -> Optional[str]:
    if not 1 <= int(num_steps) <= N_STEPS:  # noqa: F821
        return f"num_steps={num_steps} outside 1..{N_STEPS}"  # noqa: F821
    if not 1 <= int(horizon) <= MAX_HORIZON:
        return f"action_horizon={horizon} outside 1..{MAX_HORIZON}"
    return None


def x_round_receivers(shape: Shape) -> Tuple[int, int]:
    return 80, 40 + 32


def check_roles(shape: Shape) -> None:
    roles = build_roles(shape)
    rt = shape.rt
    pairs = [r for r in roles.values() if r.has(R_PAIR)]  # noqa: F821
    assert len(pairs) == 40
    cols = sorted(qkv_col(p.pair_kind, p.head, d) for p in pairs for d in (p.pair_j, p.pair_j + 4))
    assert cols == list(range(80))
    units = [r for r in roles.values() if r.has(R_UNIT)]  # noqa: F821
    assert len(units) == NH * shape.nu  # noqa: F821
    owners = sorted(r.owner_n for r in roles.values() if r.has(R_OWNER))  # noqa: F821
    assert owners == list(range(D_T))  # noqa: F821
    mlp = [r for r in roles.values() if r.has(R_MLP)]  # noqa: F821
    assert sorted(c for m in mlp for c in mlp_hcols(m.mlp_kg, m.mlp_ng)) == list(range(MLP_T))  # noqa: F821
    words = [v for k, v in DEFS.items() if k.startswith("S_") and k not in ("S_SRC0", "S_DBG", "S_CTRL")]
    reserved = (
        set(range(DEFS["S_SRC0"], DEFS["S_SRC0"] + 8))
        | set(range(DEFS["S_DBG"], DEFS["S_DBG"] + 4))
        | set(range(DEFS["S_CTRL"], DEFS["S_CTRL"] + 4))
    )
    assert len(set(words)) == len(words) and max(words) < DEFS["N_SYNC"] and not reserved & set(words)
    assert DEFS["S_CTRL"] + 4 <= DEFS["N_SYNC"]
