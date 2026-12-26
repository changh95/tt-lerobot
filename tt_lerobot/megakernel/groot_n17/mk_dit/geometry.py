# SPDX-License-Identifier: Apache-2.0
"""Geometry, 96-worker + 5-hub mapping, exact 8-bank balance, and L1 CB table for Stage 3 (GR00T_DIT)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
DEFS_PATH = os.path.join(KDIR, "gd_defs.hpp")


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

# Role bitmasks (must match gd_defs.hpp)
R_WORK = 1 << 0
R_OWN = 1 << 1
R_DEC = 1 << 2
R_ATTN = 1 << 3
R_K1 = 1 << 4
R_H0 = 1 << 5
R_H1 = 1 << 6
R_H2 = 1 << 7
R_H3 = 1 << 8
R_H4 = 1 << 9

Core = Tuple[int, int]
T8, T16, T32 = 1088, 2048, 4096
CB_LIMIT = 1380 * 1024


def wid_to_xy(wid: int) -> Core:
    """Bijection between 96 worker IDs and 2 clean contiguous rectangles inside 11x10:
      - wid 0..79  -> (0..7, 0..9):
          * 0..31  (y=0..3, x=0..7): R_DEC (32)
          * 0..47  (y=0..5, x=0..7): R_OWN (48)
          * 0..63  (y=0..7, x=0..7): R_ATTN (64)
          * 48..79 (y=6..9, x=0..7): K1 part A (32)
      - wid 80..95 -> (8..9, 0..7): K1 part B (16)
    """
    if 0 <= wid < 80:
        return (wid % 8, wid // 8)
    if 80 <= wid < 96:
        k = wid - 80
        return (8 + (k % 2), k // 2)
    raise ValueError(f"Invalid wid={wid}")


def xy_to_role_wid(x: int, y: int) -> Tuple[int, int]:
    """Return ``(role_mask, wid)`` for logical core ``(x, y)`` on an 11x10 (or 12x10) grid."""
    if x < 8 and y < 10:
        wid = y * 8 + x
        role = R_WORK
        if wid < 32:
            role |= R_DEC
        if wid < 48:
            role |= R_OWN
        if wid < 64:
            role |= R_ATTN
        if wid >= 48:
            role |= R_K1
        return role, wid
    if 8 <= x <= 9 and y < 8:
        wid = 80 + y * 2 + (x - 8)
        return R_WORK | R_K1, wid
    if x == 10 and y == 9:
        return R_H3, 0
    if x == 10 and y == 8:
        return R_H0, 0
    if x == 10 and y == 7:
        return R_H1, 0
    if x == 10 and y == 6:
        return R_H4, 0
    if x == 10 and y == 5:
        return R_H2, 0
    return 0, 0


def worker_pages_per_step(wid: int) -> int:
    """Exact bfp8 weight pages per denoising step for worker ``wid in 0..95`` (ZERO pad tiles!)."""
    tiles = 0
    if wid < 48:
        tiles += D_T + D_T  # ActionEnc W2a (48) + W3 (48)
    for l in range(N_BLOCKS):
        is_even = (l & 1) == 0
        if is_even:
            if wid < 64:
                tiles += D_T  # to_q (48)
        else:
            tiles += 2 * D_T  # to_q/k/v (96)
        if wid < 48:
            tiles += H_T  # to_out (64)
        tiles += 2 * D_T  # ff1 (96)
        tiles += F_HALF   # ff2 half (96)
    if wid < 32:
        tiles += D_T + OUT_T  # proj_out_2 (48) + ActionDec W1 (32)
    assert tiles % PAGE_TILES == 0, (wid, tiles)
    return tiles // PAGE_TILES


@dataclass
class CB:
    cb_ids: Tuple[Tuple[int, str, int, bool], ...]
    total_bytes: int


def cb_table() -> List[CB]:
    t = lambda i, f, n, u=False: CB(((i, f, T16 if f == "bf16" else T32, u),), n * (T16 if f == "bf16" else T32))
    w8_bytes = W8_PAGES * PAGE_TILES * T8  # 48 * 8 * 1088 = 417,792 B (exact lcm of 1088, 2048!)
    assert w8_bytes % T16 == 0 and w8_bytes >= OUT_T * ACT_T * T16
    work_bytes = WORK_CAP * T8  # 256 * 1088 = 278,528 B (exact lcm of 1088, 2048, 4096!)
    assert work_bytes % T16 == 0 and work_bytes % T32 == 0 and work_bytes >= D_T * T32
    return [
        CB(((CB_W8, "bfp8", T8, False), (CB_WDEC2, "bf16", T16, False)), w8_bytes),
        CB(((CB_IN0, "bfp8", T8, False), (CB_XT32, "fp32", T32, True)), IN0_CAP * T8),
        CB(
            (
                (CB_WORK, "bfp8", T8, False),
                (CB_CTX, "bf16", T16, False),
                (CB_FFH, "bfp8", T8, False),
                (CB_AKV, "bf16", T16, False),
                (CB_S16, "bf16", T16, False),
                (CB_AP, "bf16", T16, False),
                (CB_A32, "fp32", T32, True),
                (CB_STAT, "fp32", T32, False),
            ),
            work_bytes,
        ),
        t(CB_X, "fp32", 2 * RT, True),
        t(CB_SFEAT, "fp32", 1, True),
        t(CB_PART, "fp32", RT, True),
        t(CB_AQ, "bf16", 2),
        t(CB_XT, "bf16", RT * ACT_T),
        t(CB_RES, "bf16", 8),
        t(CB_BIAS, "bf16", BIAS_TILES),
        t(CB_ADA, "bf16", ADA_TILES),
        t(CB_MU, "fp32", 4, True),
        t(CB_STO, "fp32", 1),
        t(CB_O32F, "fp32", 4),
        t(CB_OUT, "bf16", OUT_CAP),
        t(CB_OUT32, "fp32", RT * ACT_T),
        CB(((CB_FO, "bfp8", T8, False),), 2 * FO_CAP * T8),
        t(CB_MSK, "bf16", 4),
        t(CB_CONST, "bf16", N_CONST),
        t(CB_M, "bf16", 1),
        t(CB_MF, "fp32", 1, True),
        CB(((CB_CTRL, "raw", CTRL_BYTES, False),), CTRL_BYTES),
        CB(((CB_SYNC, "raw", SYNC_BYTES, False),), SYNC_BYTES),
    ]


def cb_bytes() -> int:
    return sum(c.total_bytes for c in cb_table())


def rect_coords(noc: Callable[[Core], Core], lo: Core, hi: Core) -> List[int]:
    a, b = noc(lo), noc(hi)
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]


def core_args(
    gx: int,
    gy: int,
    noc: Callable[[Core], Core],
    core_plan: Dict[int, Tuple[int, int, int]],
) -> Dict[Core, List[int]]:
    if gx < 11 or gy < 10:
        raise ValueError(f"GR00T_DIT requires grid >= 11x10, got {gx}x{gy}")
    out: Dict[Core, List[int]] = {}
    for y in range(gy):
        for x in range(gx):
            role, wid = xy_to_role_wid(x, y)
            myx, myy = noc((x, y))
            bank, off, np_step = core_plan.get(wid, (0, 0, 0)) if (role & R_WORK) else (0, 0, 0)
            pairx = pairy = q0x = q0y = q1x = q1y = ktx = kty = 0
            if role & R_WORK:
                twin = (wid + 48) if wid < 48 else (wid - 48)
                pairx, pairy = noc(wid_to_xy(twin))
                if wid < 32:
                    # Even Q: wid/2 and 32+wid/2; Odd Q: 32+wid (for r=1); KV twin: 32+wid
                    q0x, q0y = noc(wid_to_xy(wid // 2))
                    q1x, q1y = noc(wid_to_xy(32 + wid // 2))
                    ktx, kty = noc(wid_to_xy(32 + wid))
                    # Wait: on odd blocks wid < 32 sends r=1 Q to 32+wid -> note q0x/q0y in odd block uses me.ktx/me.kty!
                elif wid < 64:
                    q0x, q0y = noc(wid_to_xy(wid // 2))
                    q1x, q1y = noc(wid_to_xy(32 + wid // 2))
                    ktx, kty = noc(wid_to_xy(wid - 32))
                else:
                    # wid 64..95: odd V sends to h=wid-64 and 32+h
                    h = wid - 64
                    q0x, q0y = noc(wid_to_xy(h))
                    q1x, q1y = noc(wid_to_xy(32 + h))
            a = [0] * N_RT_ARGS
            a[A_ROLE], a[A_WID] = role, wid
            a[A_MYX], a[A_MYY] = myx, myy
            a[A_BANK], a[A_W8_OFF], a[A_W8_PAGES] = bank, off, np_step
            a[A_PAIRX], a[A_PAIRY] = pairx, pairy
            a[A_Q0X], a[A_Q0Y] = q0x, q0y
            a[A_Q1X], a[A_Q1Y] = q1x, q1y
            a[A_KTX], a[A_KTY] = ktx, kty
            out[(x, y)] = a
    return out
