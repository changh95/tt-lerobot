# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Geometry of the pi0 expert megakernel (Stage 3: PI0_EXPERT): shapes, core map, CB table, DRAM bank plan.

Pure Python (no ttnn). Constants are parsed directly from ``kernels/mk_defs.hpp`` (single source of truth).
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

TILE = 32
TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "fp32": 4096}
KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "mk_defs.hpp")

GRID = (11, 10)
H0 = (10, 9)
H1 = (10, 8)
KL = (8, 4)
N_BANKS = 8

SUBCHUNK_MODE = os.environ.get("PI05_EXPERT_SUBCHUNK", "auto")
if SUBCHUNK_MODE not in ("0", "auto"):
    raise ValueError(f"PI05_EXPERT_SUBCHUNK={SUBCHUNK_MODE!r}: expected 0 or auto")
DST_PASS_TILES = 7
MAX_CHT = 2 * DST_PASS_TILES if SUBCHUNK_MODE == "auto" else DST_PASS_TILES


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
    prefix_len: int  # P' (valid + pad prefix rows)
    suffix_rows: int  # S (tile-padded suffix rows: row 0 = state, rows 1..H = actions)
    chunk_tiles: int  # key tiles per attention unit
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
            raise ValueError(f"{self.name}: {self.nu} units per head column exceed the {GRID[1]} grid rows")
        if self.chunk_tiles > MAX_CHT:
            raise ValueError(f"chunk_tiles={self.chunk_tiles} > MAX_CHT={MAX_CHT}")
        if self.nch > 6:
            raise ValueError("merge keeps NCH weights in DST 1..NCH: NCH <= 6")
        if self.rt not in (1, 2):
            raise ValueError("RT must be 1 or 2")
        if (self.nch - 1) * self.chunk_tiles > self.pt:
            raise ValueError("suffix key tiles fall outside the last chunk")
        if self.ring_layers not in (1, 2):
            raise ValueError("ring_layers must be 1 or 2")


def chunking(prefix_tiles: int, suffix_rows: int) -> Tuple[int, int]:
    """(CHT, NCH) for ``prefix_tiles`` and ``suffix_rows``; enforces NCH >= 5 so CB_PART holds >= 32 tiles for H0."""
    rt = suffix_rows // TILE
    need = prefix_tiles + rt
    # Prefer NCH >= 5 so CB_PART has DH_T * (NCH - 1) >= 32 tiles (holds one full 1024-wide row on H0).
    for min_nch in (5, 1):
        for cht in range(max(1, rt), MAX_CHT + 1):
            for nch in range(min_nch, 7):
                if nch * rt <= GRID[1] and nch * cht >= need:
                    return cht, nch
        for cht in range(max(1, rt), 8):
            for nch in range(min_nch, 7):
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
            c.bits |= R_PAIR | R_XRECV
            c.pair_kind = PK_Q if x < 8 else (PK_K if x == 8 else PK_V)
            c.pair_j = y
            c.head = x if x < 8 else 0
    for h in range(NH):
        for kc in range(shape.nch):
            for r in range(rt // shape.unit_rows):
                c = roles[(h, kc * (rt // shape.unit_rows) + r)]
                c.bits |= R_UNIT
                c.head, c.unit_r, c.unit_kc = h, r, kc
                if kc == 0:
                    c.bits |= R_MERGER
                if kc == shape.nch - 1:
                    c.bits |= R_LASTCH
        roles[(h, 0)].bits |= R_QLEAD
    roles[KL].bits |= R_KL
    for n in range(D_T):
        c = roles[owner_xy(n)]
        c.bits |= R_OWNER
        c.owner_n = n
    for kg in range(8):
        for ng in range(8):
            c = roles[(ng, kg)]
            c.bits |= R_MLP
            c.mlp_kg, c.mlp_ng = kg, ng
        roles[(0, kg)].bits |= R_ROWLEAD
    roles[H0].bits |= R_H0
    roles[H1].bits |= R_H1
    return roles


def qkv_col(kind: int, head: int, d: int) -> int:
    if kind == PK_Q:
        return head * DH_T + d
    return NH * DH_T + (0 if kind == PK_K else DH_T) + d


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
    fmt: str  # bf16 | bfp8 | fp32 | raw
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
        CBSpec(CB_IN0, "in0", "bf16", 64 * rt, b16),
        CBSpec(CB_W8, "w8", "bfp8", shape.ring_layers * W8_PAGES * PAGE_TILES, b8),
        CBSpec(CB_W16, "w16", "bf16", shape.ring_layers * W16_PAGES * PAGE_TILES, b16),
        CBSpec(CB_WC, "wc", "bf16", WC_PAGES * PAGE_TILES, b16),
        CBSpec(CB_RTOK, "rtok", "bf16", 1, 32),
        CBSpec(CB_QKVO, "qkvo", "bf16", 2 * rt, b16),
        CBSpec(CB_TAB, "tab", "bf16", 4 * rt, b16),
        CBSpec(CB_Q, "q", "bf16", DH_T * rt, b16),
        CBSpec(CB_KSV, "ksv", "bf16", 2 * DH_T * rt, b16),
        CBSpec(CB_KV, "kv", "bfp8", 2 * cht * DH_T, b8),
        CBSpec(CB_MASK, "mask", "bf16", shape.unit_rows * cht, b16),
        CBSpec(CB_S, "s", "bf16", cht, b16),
        CBSpec(CB_M, "m", "bf16", 1, b16),
        CBSpec(CB_MF, "mf", "bf16", 1, b16),
        CBSpec(CB_L, "l", "fp32", 1, f32, fp32_unpack=True),
        CBSpec(CB_OP, "op", "bf16", DH_T, b16),
        CBSpec(CB_PART, "part", "bf16", DH_T * (nch - 1), b16),
        CBSpec(CB_PM, "pm", "bf16", nch - 1, b16),
        CBSpec(CB_PL, "pl", "fp32", nch - 1, f32, fp32_unpack=True),
        CBSpec(CB_D, "d", "fp32", nch, f32),
        CBSpec(CB_CTXO, "ctxo", "bf16", DH_T, b16),
        CBSpec(CB_XRES, "xres", "fp32", rt, f32, fp32_unpack=True),
        CBSpec(CB_XS, "xs", "bf16", rt, b16),
        CBSpec(CB_H, "h", "bf16", 2 * rt, b16),
        CBSpec(CB_HG, "hg", "bf16", 16 * rt, b16),
        CBSpec(CB_DP, "dp", "bf16", 4 * rt, b16),
        CBSpec(CB_RED, "red", "bf16", 8 * rt, b16),
        CBSpec(CB_CONST, "const", "bf16", N_CONST, b16),
        CBSpec(CB_SCR, "scr", "fp32", 2, f32),
        CBSpec(CB_SCR16, "scr16", "bf16", rt, b16),
        CBSpec(CB_ROUT, "rout", "bf16", rt, b16),
        CBSpec(CB_SYNC, "sync", "raw", 1, N_SYNC * SYNC_STRIDE),
    ]
    ids = [c.cb_id for c in t]
    if sorted(ids) != list(range(N_CBS)):
        raise AssertionError(f"CB ids must be dense 0..{N_CBS - 1}: {sorted(ids)}")
    return t


def cb_union_bytes(shape: Shape) -> int:
    return sum(c.total_bytes for c in cb_table(shape))


def core_streams(role: CoreRole, shape: Shape) -> Dict[str, List[Tuple[str, int]]]:
    """Per-layer streams for compute cores (all bfp8 in w8!), or per-step streams for H0."""
    w8: List[Tuple[str, int]] = []
    w16: List[Tuple[str, int]] = []
    wc: List[Tuple[str, int]] = []
    if role.has(R_H0):
        # Step-invariant W16: W_fused_in (4) + W_out' (4) + b_out (1) = 9 pages
        # Per-step WC (separate h0_wc tensor): b_fused_in[s] (4) = 4 pages
        w16 = [("w_fused_in", 4), ("w_out", 4), ("b_out", 1)]
        wc = [("b_fused_in", 4)]
        assert sum(p for _, p in w16) == H0_W16_PAGES
        assert sum(p for _, p in wc) == H0_WC_PAGES
        return {"w8": w8, "w16": w16, "wc": wc}
    if role.has(R_PAIR):
        w8.append(("qkv", 8))
    if role.has(R_OWNER):
        w8.append(("wo", 8))
    if role.has(R_MLP):
        w8.append(("ug", 16))
        w8.append(("wd", 8))
    return {"w8": w8, "w16": w16, "wc": wc}


def pages_per_step(role: CoreRole, shape: Shape) -> Dict[str, int]:
    st = core_streams(role, shape)
    if role.has(R_H0):
        return {k: sum(p for _, p in v) for k, v in st.items()}
    out = {k: N_LAYERS * sum(p for _, p in v) for k, v in st.items()}
    if role.has(R_OWNER):
        out["w8"] += 4  # W_at2[:, owner_n] = 32 K tiles = 4 bfp8 pages once per step at l==0
    return out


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
    """Greedy byte balance of streaming cores over the 8 DRAM banks (H0 WC lives in its own h0_wc tensor)."""
    roles = build_roles(shape)
    plan = BankPlan()
    items = []
    for xy, r in roles.items():
        p = pages_per_step(r, shape)
        if sum(p.values()) == 0:
            continue
        b = p["w8"] * PAGE_TILES * TILE_BYTES["bfp8"] + p["w16"] * PAGE_TILES * TILE_BYTES["bf16"]
        items.append((b, xy, p))
    items.sort(key=lambda t: (-t[0], t[1]))
    load = [0] * N_BANKS
    t8 = [0] * N_BANKS
    t16 = [0] * N_BANKS
    for b, xy, p in items:
        bank = min(range(N_BANKS), key=lambda i: (load[i], i))
        load[bank] += b
        plan.bank[xy] = bank
        plan.pages[xy] = p
        plan.off8[xy] = t8[bank] * TILE_BYTES["bfp8"]
        t8[bank] += p["w8"] * PAGE_TILES
        plan.off16[xy] = t16[bank] * TILE_BYTES["bf16"]
        t16[bank] += p["w16"] * PAGE_TILES
        plan.offc[xy] = 0  # H0 WC is indexed at s * H0_WC_PAGES * PAGE_TILES * 2048 inside h0_wc
    plan.tiles8_per_bank = max(t8)
    plan.tiles16_per_bank = max(t16)
    return plan


# Max action horizon H: suffix has 1 state token + H action tokens <= 64 -> H <= 63
MAX_HORIZON = 63


def megakernel_refusal(num_steps: int, horizon: int = 1) -> Optional[str]:
    if not 1 <= int(num_steps) <= N_STEPS:
        return f"num_denoising_steps={num_steps} (supported: 1..{N_STEPS})"
    if not 1 <= int(horizon) <= MAX_HORIZON:
        return f"action_horizon={horizon} (pi0 suffix holds 1 state + H actions <= 64: H in 1..{MAX_HORIZON})"
    return None


def mcast_rects(shape: Shape) -> Dict[str, Tuple[Tuple[int, int], Tuple[int, int], List[Tuple[int, int]]]]:
    return {
        "rx": ((0, 0), (9, 3), [H0]),
        "rm": ((0, 0), (7, 7), [H0]),
        "ro": ((0, 4), (7, 7), [H1, H0]),
        "rk": ((0, shape.nu - shape.nu // shape.nch), (7, shape.nu - 1), [KL]),
        "row": ((0, 0), (7, 0), [(0, 0)]),
        "ra": ((0, 0), (GRID[0] - 1, GRID[1] - 1), [H0]),
        "col": ((0, 0), (0, shape.nu - 1), [(0, 0)]),
    }


def mcast_dest_count(lo, hi, sender) -> int:
    n = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1)
    return n - (1 if lo[0] <= sender[0] <= hi[0] and lo[1] <= sender[1] <= hi[1] else 0)


def x_round_receivers(shape: Shape) -> Tuple[int, int]:
    return 40, 40


def kernel_mcast_counts(shape: Shape, brisc_src: Optional[str] = None) -> Dict[str, int]:
    if brisc_src is None:
        with open(os.path.join(KDIR, "mk_brisc.cpp")) as f:
            brisc_src = f.read()
    n_rx, _ = x_round_receivers(shape)
    env = {
        "RT": shape.rt,
        "NU": shape.nu,
        "NRU": shape.nu // shape.nch,
        "me.n_cores": GRID[0] * GRID[1],
        "ct_arg(C_N_RX)": n_rx,
    }
    out = {}
    for name in ("rx", "rm", "ro", "rk", "row", "ra", "col"):
        m = re.search(r"me\." + name + r" = \{[^;]*?,\s*([^,;{}]+)\};", brisc_src)
        if m is None:
            raise AssertionError(f"mk_brisc.cpp: no 'me.{name} = {{...}}' setup line")
        expr = m.group(1).strip()
        for k, v in env.items():
            expr = expr.replace(k, str(v))
        if not re.fullmatch(r"[0-9 *+\-]+", expr):
            raise AssertionError(f"mk_brisc.cpp: me.{name} count {m.group(1)!r} is not a known expression")
        out[name] = int(eval(expr))
    return out


def check_roles(shape: Shape) -> None:
    roles = build_roles(shape)
    rt = shape.rt
    pairs = [r for r in roles.values() if r.has(R_PAIR)]
    assert len(pairs) == 40
    cols = sorted(qkv_col(p.pair_kind, p.head, d) for p in pairs for d in (p.pair_j, p.pair_j + 4))
    assert cols == list(range(80))
    units = [r for r in roles.values() if r.has(R_UNIT)]
    assert len(units) == NH * shape.nu
    # H0 writes 32 tiles (row 0) into CB_PART -> require DH_T * (NCH - 1) >= 32
    assert DH_T * (shape.nch - 1) >= 32, f"{shape.name}: CB_PART ({DH_T * (shape.nch - 1)} tiles) < 32 tiles for H0"
    keys = sorted(
        (u.head, u.unit_r + rr, t)
        for u in units
        for rr in range(shape.unit_rows)
        for t in range(u.unit_kc * shape.chunk_tiles, (u.unit_kc + 1) * shape.chunk_tiles)
    )
    assert keys == sorted((h, r, t) for h in range(NH) for r in range(rt) for t in range(shape.nkt))
    owners = sorted(r.owner_n for r in roles.values() if r.has(R_OWNER))
    assert owners == list(range(D_T))
    mlp = [r for r in roles.values() if r.has(R_MLP)]
    hc = sorted(c for m in mlp for c in mlp_hcols(m.mlp_kg, m.mlp_ng))
    assert hc == list(range(MLP_T))
    kc = kernel_mcast_counts(shape)
    for name, (lo, hi, senders) in mcast_rects(shape).items():
        for snd in senders:
            assert kc[name] == mcast_dest_count(lo, hi, snd), (name, kc[name], lo, hi, snd)
    assert DEFS["C_V_ADDR"] + N_LAYERS <= DEFS["N_COMMON_ARGS"]
    assert DEFS["N_COMMON_ARGS"] == 108
