# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Geometry of the prefix engine (Stages 1 & 2: VISION + PREFIX), mirroring ``kernels_p2/pe_common.hpp``."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List

from . import geometry as G
from . import profile

KDIR2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_p2")
PE_DEFS_PATH = os.path.join(KDIR2, "pe_defs.hpp")


def parse_pe_defs(path: str = PE_DEFS_PATH, ncol: int = profile.PE_NCOL) -> Dict[str, int]:
    if ncol not in (11, 12):
        raise ValueError(f"prefix engine runs on 11 or 12 columns, not {ncol}")
    out: Dict[str, int] = {}
    lit = re.compile(r"^\s*constexpr\s+uint32_t\s+([A-Z_0-9]+)\s*=\s*([0-9]+)\s*;")
    tern = re.compile(r"^\s*constexpr\s+uint32_t\s+([A-Z_0-9]+)\s*=\s*NCOL\s*==\s*11\s*\?\s*([0-9]+)\s*:\s*([0-9]+)\s*;")
    with open(path) as f:
        for line in f:
            m, t = lit.match(line), tern.match(line)
            if re.match(r"^\s*constexpr\s+uint32_t\s+NCOL\s*=\s*PE_NCOL\s*;", line):
                name, val = "NCOL", ncol
            elif m:
                name, val = m.group(1), int(m.group(2))
            elif t:
                name, val = t.group(1), int(t.group(2) if ncol == 11 else t.group(3))
            else:
                continue
            if name in out:
                raise ValueError(f"pe_defs.hpp defines {name} twice")
            out[name] = val
    return out


PD = parse_pe_defs()
globals().update(PD)
PE_GRID = (NCOL, GRID_Y)  # noqa: F821

T16, T8, T32 = 2048, 1088, 4096
SV_LN1W, SV_LN1B, SV_BQKV, SV_BO, SV_LN2W, SV_LN2B, SV_BFC1, SV_BFC2, SV_N = 0, 36, 72, 216, 252, 288, 324, 460, 496
VV_G1, VV_G2, VV_N = 0, 64, 128
GV_PLNW, GV_PLNB, GV_BPROJ, GV_N = 0, 36, 72, 136
S_NK, S_CH, V_CH = 8, 8, 6
N_BANKS = 8
W_BUDGET = 8 * 34816
IN0_SLOTS = 4
IN0_CHUNK = 16


@dataclass(frozen=True)
class PShape:
    name: str
    mt: int
    ptv: int
    rv: int
    lt: int
    ntok: int
    img: int = 2
    ncg: int = NCG_V  # noqa: F821
    force_spill: bool = False
    nnorm: int = 0

    @property
    def norm_cores(self) -> int:
        if self.nnorm:
            return self.nnorm
        return NCORES if self.mt * self.ncg <= NCORES and self.s_m * NCG_S <= NCORES else (NCORES - 1) // 12 * 12  # noqa: F821

    @property
    def merge_spill(self) -> bool:
        return self.v_np > 6 or self.force_spill

    @property
    def norm_rounds(self) -> int:
        return 1 if self.norm_cores == NCORES else 2  # noqa: F821

    @property
    def s_m(self) -> int:
        return S_IMG * self.img  # noqa: F821

    @property
    def v_np(self) -> int:
        return (self.ptv + V_CH - 1) // V_CH


def prefix_shape(cameras: int, prompt_len: int, name: str = "") -> PShape:
    if prompt_len % 32:
        raise ValueError(f"prompt_len={prompt_len} is not a multiple of 32")
    ptv = cameras * S_IMG + prompt_len // 32  # noqa: F821
    rpb = -(-ptv // 8)
    rv = -(-ptv // rpb)
    mt = rv * rpb
    return PShape(
        name or f"c{cameras}_l{prompt_len}",
        mt=mt,
        ptv=ptv,
        rv=rv,
        lt=prompt_len // 32,
        ntok=prompt_len,
        img=cameras,
    )


def vision_groups(img: int) -> List[tuple]:
    return [(i, min(2, img - i)) for i in range(0, img, 2)]


@dataclass
class Op:
    op: int
    kind: int = 0
    what: int = 0
    layer: int = 0
    mode: int = 0
    mt: int = 0
    nb: int = 0
    rpb: int = 0
    kt: int = 0
    np: int = 0
    piece: int = 0
    wbf16: int = 0
    epi: int = 0
    fid_hi: int = 0
    nkind: int = 0
    nk: int = 0
    items: int = 0


def split_n(total: int, c: int) -> int:
    return total // NCOL + (1 if c < total % NCOL else 0)  # noqa: F821


def split_0(total: int, c: int) -> int:
    return c * (total // NCOL) + min(c, total % NCOL)  # noqa: F821


def describe(op: int, ps: PShape) -> Op:
    o = Op(op)
    if op == 0:
        what, layer = W_PATCH, 0
    elif op < OP_POSTLN:
        layer, what = (op - OP_S0) // OPS_PER_LAYER, W_SLN1 + (op - OP_S0) % OPS_PER_LAYER
    elif op == OP_POSTLN:
        what, layer = W_POSTLN, 0
    elif op == OP_PROJ:
        what, layer = W_PROJ, 0
    elif op == OP_EMBED:
        what, layer = W_EMBED, 0
    else:
        layer, what = (op - OP_V0) // OPS_PER_LAYER, W_VRMS1 + (op - OP_V0) % OPS_PER_LAYER
    o.what, o.layer = what, layer

    def mm(mode, mt, nb, kt, np_, piece, epi, wbf16, fid_hi):
        o.kind, o.mode, o.mt, o.nb, o.rpb, o.kt, o.np, o.piece = K_MM, mode, mt, nb, mt // nb, kt, np_, piece
        o.epi, o.wbf16, o.fid_hi = epi, wbf16, fid_hi

    if what == W_PATCH:
        mm(MM_R, ps.s_m, S_R, S_KP, S_D // 2, S_KP, E_POS, 1, 1)
    elif what == W_SQKV:
        mm(MM_R, ps.s_m, S_R, S_D, S_NQKV // 2, S_PIECE, E_BIAS, 0, 1)
    elif what == W_SO:
        mm(MM_R, ps.s_m, S_R, S_DCTX, S_D // 2, S_PIECE_O, E_RES_BIAS, 0, 1)
    elif what == W_SFC1:
        mm(MM_R, ps.s_m, S_R, S_D, S_I // 2, S_PIECE, E_BIAS_GELU, 0, 1)
    elif what == W_SFC2:
        mm(MM_R, ps.s_m, S_R, S_I, S_D // 2, S_PIECE_2, E_RES_BIAS, 0, 1)
    elif what == W_PROJ:
        mm(MM_R, ps.s_m, S_R, S_D, V_D // 2, S_PIECE, E_BIAS, 0, 1)
    elif what == W_VQKV:
        mm(MM_R, ps.mt, ps.rv, V_D, V_NQKV // 2, V_PIECE, E_ROPE, 0, 0)
    elif what == W_VO:
        mm(MM_R, ps.mt, ps.rv, V_D, V_D // 2, V_PIECE, E_RES, 0, 0)
    elif what == W_VGU:
        mm(MM_R, ps.mt, ps.rv, V_D, V_I, V_PIECE, E_GEGLU, 0, 0)
    elif what == W_VDOWN:
        mm(MM_S, ps.mt, ps.rv, V_I, V_D // 2, V_PIECE, E_RES, 0, 0)
    elif what in (W_SLN1, W_SLN2, W_POSTLN):
        o.kind, o.nkind, o.nk, o.items = K_NORM, N_LN, S_D, ps.s_m * NCG_S
    elif what in (W_VRMS1, W_VRMS2):
        o.kind, o.nkind, o.nk, o.items = K_NORM, N_RMS, V_D, ps.mt * ps.ncg
    elif what == W_SATTN:
        o.kind, o.items = K_ATTN, ps.img * S_HEADS * 3
    elif what == W_VATTN:
        o.kind, o.items = K_ATTN, ps.mt * (V_H // 2)
    elif what == W_EMBED:
        o.kind, o.items = K_EMBED, (ps.lt + (ps.mt - ps.ptv)) * 4
    else:
        o.kind = K_NOP
    return o


def mm_pairs(o: Op, x: int) -> int:
    return split_n(o.np, x)


def mm_pair0(o: Op, x: int) -> int:
    return split_0(o.np, x)


def mm_nq(o: Op) -> int:
    return o.kt // o.piece


def mm_wtile(o: Op) -> int:
    return T16 if o.wbf16 else T8


def mm_page_tiles(o: Op) -> int:
    return 2 * o.piece


def mm_page_bytes(o: Op) -> int:
    return mm_page_tiles(o) * mm_wtile(o)


def mm_in0_page_tiles(o: Op) -> int:
    return o.rpb * o.piece if o.mode == MM_S else o.rpb * o.kt


def op_pages_total(o: Op) -> int:
    return o.np * mm_nq(o)


def op_bank_bytes(o: Op) -> int:
    return -(-op_pages_total(o) // N_BANKS) * mm_page_bytes(o)


def mm_arena_off(o: Op, ps: PShape) -> int:
    if o.what in (W_PATCH, W_PROJ, W_VQKV):
        return 0
    first = W_VO if o.what >= W_VRMS1 else W_SQKV
    off = 0
    for w in range(first, o.what):
        if w in (W_SATTN, W_SLN2, W_VATTN, W_VRMS2):
            continue
        off += op_bank_bytes(describe(o.op - (o.what - w), ps))
    return off


def pair_col(o: Op, p: int, t: int) -> int:
    if o.what == W_VQKV:
        if p < 32:
            return (p // 4) * 8 + (p % 4) + 4 * t
        j = (p - 32) % 4
        return (64 if p < 36 else 72) + j + 4 * t
    if o.what == W_VGU:
        return p + V_I * t
    return 2 * p + t


def _al(b: int) -> int:
    return (b + 63) & ~63


def in0_is_bfp8(what: int) -> bool:
    return what != W_PATCH  # noqa: F821


def mm_s_grp(rp: int) -> int:
    return 4 if rp <= 3 else 2


def mm_in0_slots(rp: int) -> int:
    return 2 * mm_s_grp(rp)


def layout(o: Op, ps: PShape) -> Dict[str, int]:
    y: Dict[str, int] = {}
    a = 0

    def take(name, nbytes):
        nonlocal a
        y[name] = a
        a += _al(nbytes)

    if o.kind == K_MM:
        rp = o.rpb
        in0_tb = T8 if in0_is_bfp8(o.what) else T16
        y["in0_bytes"] = mm_in0_slots(rp) * mm_in0_page_tiles(o) * T8 if o.mode == MM_S else rp * o.kt * in0_tb
        take("in0", y["in0_bytes"])
        y["w_slots"] = min(8, W_BUDGET // mm_page_bytes(o))
        take("w", y["w_slots"] * mm_page_bytes(o))
        take("s16", (8 * (ps.mt // ps.rv) if ps.mt // ps.rv > 3 else 24) * T16)
        take("s32", 4 * rp * T16)
        take("o16", 4 * rp * T16)
        take("o8", 4 * rp * T8)
        take("o32", 4 * rp * T32)
        if o.mode == MM_S:
            take("part", (4 if rp > 4 else 3) * 2 * rp * T32)
        elif o.epi == E_ROPE and ps.mt // ps.rv > 3:
            take("part", 2 * rp * T32)
        stage = max(mm_page_bytes(o), rp * o.piece * in0_tb)
        if o.mode == MM_S:
            stage = max(stage, mm_in0_page_tiles(o) * T8)
        y["stage_bytes"] = stage
        y["stage"] = 0
    elif o.kind == K_NORM:
        take("x32", o.nk * T16)
        take("o16", (24 if ps.norm_rounds == 2 else 8) * T8)
        take("scr", 2 * T32)
        take("r", 2 * (NCG_S if o.nkind == N_LN else ps.ncg) * ps.norm_rounds * T32)
        take("o32", 2 * T32)
        take("cst", PC_N * T16)
    elif o.kind == K_ATTN:
        v = o.what == W_VATTN
        ss_n = ps.ptv if v else 16
        dh = V_DH if v else S_DH
        take("q", (2 * V_DH if v else 3 * S_DH) * T8)
        take("kv", 2 * (ps.ptv * V_DH if v else S_NK * S_DH) * T8)
        take("msk", (ps.ptv if v else 1) * T16)
        take("ss", ss_n * T16)
        take("m", (1 if v else 2) * T16)
        take("mf", T16)
        take("l", T32)
        take("op", ss_n * T16)
        take("pm", T16)
        take("pl", (1 if v else 2) * T32)
        take("d", T32)
        take("o16", 2 * dh * T8)
        take("cst", PC_N * T16)
    elif o.kind == K_EMBED:
        take("tok", max(ps.ntok * 4, 64))
        take("rm", 16 * T16)
        take("s16", 16 * T16)
        take("o32", 16 * T16)
        take("cst", PC_N * T16)
    y["end"] = a
    if o.kind == K_MM:
        y["end"] = max(a, 2 * y["stage_bytes"])
    return y


def all_ops(ps: PShape) -> List[Op]:
    return [describe(i, ps) for i in range(N_OPS)]


def arena_need(ps: PShape, ops=(0, N_OPS)) -> int:
    return max(layout(describe(i, ps), ps)["end"] for i in range(ops[0], ops[1]))


PFMT = {
    P_IN0: "bf16",
    P_IN08: "bfp8",
    P_W8: "bfp8",
    P_W16: "bf16",
    P_S16: "bf16",
    P_S32: "bf16",
    P_PART: "fp32",
    P_O16: "bf16",
    P_O8: "bfp8",
    P_O32: "fp32",
    P_X32: "bf16",
    P_SCR: "fp32",
    P_R: "fp32",
    P_Q: "bf16",
    P_KV8: "bfp8",
    P_KV16: "bf16",
    P_MSK: "bf16",
    P_SS: "bf16",
    P_M: "bf16",
    P_MF: "bf16",
    P_L: "fp32",
    P_OP: "bf16",
    P_PM: "bf16",
    P_PL: "fp32",
    P_D: "fp32",
    P_CONST: "bf16",
    P_RM: "bf16",
    P_TOK: "raw",
}
P_FP32_UNPACK = (P_PART, P_L, P_PL)
PSYNC_BYTES = PS_WORDS * PSTRIDE


def check_ops(ps: PShape, group: bool = False) -> None:
    ops = all_ops(ps)
    assert len(ops) == N_OPS
    for o in ops:
        if ps.img > 2 and o.op < OP_EMBED:
            continue
        if o.kind == K_MM:
            assert o.mt % o.nb == 0 and o.kt % o.piece == 0, o
            assert o.nb <= 8, o
            assert o.mode != MM_R or o.kt // o.piece <= min(PS_IV_N, NCOL), o
            assert 2 * o.rpb <= 6 or o.epi in (E_NONE, E_GEGLU, E_POS, E_RES, E_ROPE), o
            assert 2 * o.rpb <= 8 or (o.rpb <= 5 and o.mt == ps.mt), o
            assert max(mm_pairs(o, x) for x in range(NCOL)) <= 64
            if o.mode == MM_S:
                assert max(mm_pairs(o, x) for x in range(NCOL)) <= 3, o
            lay = layout(o, ps)
            assert lay["w_slots"] >= 2, o
            if o.rpb > 4 and o.mode == MM_R:
                assert lay["w_slots"] % mm_nq(o) == 0, (o, lay["w_slots"])
        if o.kind == K_ATTN and o.what == W_VATTN:
            assert ps.v_np <= 7
    assert ps.mt >= ps.ptv
    nn = ps.norm_cores
    assert nn <= NCORES and ps.mt * ps.ncg <= ps.norm_rounds * nn
    assert ps.norm_rounds == 1 or (nn % NCG_S == 0 and nn % ps.ncg == 0)
    assert ps.mt * (V_H // 2) <= 2 * NCORES
    assert group or ps.s_m + ps.lt == ps.ptv
    if ps.img > 2:
        import dataclasses

        for _, n in vision_groups(ps.img):
            check_ops(dataclasses.replace(ps, img=n), group=True)
        return
    assert ps.s_m % S_R == 0 and ps.s_m * NCG_S <= NCORES and ps.img * S_HEADS * 3 <= NCORES
