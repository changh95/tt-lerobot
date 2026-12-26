"""Stage 1 (``LBV2_VISION``) host driver: 24L Qwen3-VL-4B ViT + 3 DeepStack + Final Merger (out=2560, 1..3 cams)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .weights import LingBotVLAv2FoldedWeights, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
LV_KERNELS = {r: str(KDIR / f"lv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

T8, T16, T32 = 1088, 2048, 4096
D_T, F_T, HD_T, NHEAD, NHU = 32, 128, 2, 16, 48
N_BLOCKS, PE_T, RB, NB, MT, CAM_T = 24, 24, 2, 8, 16, 8
N_MRG, MK_T, MN_T, MM_T = 4, 128, 80, 4
C_MAX, NX_MAX, NF_MAX, NH_MAX, NM_MAX = 12, 3, 12, 6, 8
FB, FB_BLKS, MFB, MFB_BLKS, PAGE_TILES = 3, 4, 6, 2, 8
RB_1, MT_1, MM_T_1 = 1, 8, 2
INF_CAP, FO_CAP, OUT_CAP, N_MU, N_CONST, SYNC_BYTES = 384, 6, 12, 12, 30, 2048

CB_W, CB_INX, CB_INF, CB_INA, CB_PIX, CB_X = 0, 1, 2, 3, 4, 5
CB_STAT, CB_SUM, CB_STO, CB_TOT, CB_MU, CB_MU32 = 6, 7, 8, 9, 10, 11
CB_EXT, CB_N, CB_TAB, CB_OUT, CB_FO, CB_CONST = 12, 13, 14, 15, 16, 17
CB_KK, CB_VV, CB_AQ, CB_A32, CB_AP, CB_S16 = 18, 19, 20, 21, 22, 23
CB_M, CB_MF, CB_SYNC, CB_O32, CB_PB = 24, 25, 26, 27, 28

R_BAND, R_FEED, R_HUB, R_MRG, R_KVR = 1, 2, 4, 8, 16
N_RT_ARGS, N_COMMON_ARGS = 48, 51
SLOTS_DEFAULT = 40
Core = Tuple[int, int]


def _split(total: int, parts: int) -> List[int]:
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


@dataclass
class _Column:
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
        return self.nh * HD_T * (D_T + 1) + self.nx * (D_T + 1) + self.nf * (D_T + 1) + self.nx * (F_T + 1)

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


def _balance_columns(c: int) -> List[_Column]:
    nh = [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 6] if c == 11 else _split(NHU, c)[::-1]
    load = [h * HD_T * (D_T + 1) for h in nh]
    nx, nf, nm = [0] * c, [0] * c, [0] * c
    for size in sorted(_split(D_T, c), reverse=True):
        i = min((i for i in range(c) if nx[i] == 0), key=lambda i: (load[i], i))
        nx[i] = size
        load[i] += size * (D_T + 1 + F_T + 1)
    for size in sorted(_split(F_T, c), reverse=True):
        i = min((i for i in range(c) if nf[i] == 0), key=lambda i: (load[i], i))
        nf[i] = size
        load[i] += size * (D_T + 1)
    for size in sorted(_split(MN_T, c), reverse=True):
        i = min((i for i in range(c) if nm[i] == 0), key=lambda i: (load[i], i))
        nm[i] = size
    cols, h0, n0, f0, m0 = [], 0, 0, 0, 0
    for i in range(c):
        cols.append(_Column(i, h0, nh[i], n0, nx[i], f0, nf[i], m0, nm[i]))
        h0, n0, f0, m0 = h0 + nh[i], n0 + nx[i], f0 + nf[i], m0 + nm[i]
    assert (h0, n0, f0, m0) == (NHU, D_T, F_T, MN_T)
    assert max(nx) <= NX_MAX and max(nf) <= NF_MAX and max(nh) <= NH_MAX and max(nm) <= NM_MAX
    return cols


@dataclass
class _Geometry:
    gx: int
    gy: int
    cols: List[_Column]
    strips: List[Tuple[int, int, int]] = field(default_factory=list)
    items: Dict[int, List[int]] = field(default_factory=dict)
    cams: int = 2

    @property
    def rb(self) -> int:
        return RB if self.cams == 2 else RB_1

    @property
    def mt(self) -> int:
        return MT if self.cams == 2 else MT_1

    @property
    def mm_t(self) -> int:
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

    def pair_of(self, idx: int) -> Optional[int]:
        x, y = self.core(idx)
        for p, (sx, y0, y1) in enumerate(self.strips):
            if sx == x and y0 <= y <= y1:
                return p
        return None

    def kv_reader(self, pair: int) -> int:
        x, y0, y1 = self.strips[pair]
        return y1 * self.gx + x

    def page0(self, x: int, kind: str) -> int:
        return sum(getattr(c, kind + "_pages") for c in self.cols[:x])


def _build_geo(gx: int, gy: int, cams: int = 2) -> _Geometry:
    g = _Geometry(gx, gy, _balance_columns(gx), cams=cams)
    rows = [(0, 2), (3, 5), (6, 9)] if cams == 2 else [(0, 4), (5, 9)]
    if cams == 2:
        cand = [(x, *rows[2]) for x in range(gx)] + [(x, *r) for r in rows[:2] for x in range(gx)]
    else:
        cand = [(x, *r) for r in rows for x in range(gx)]
    g.strips = cand[: cams * NHEAD]
    for pair in range(cams * NHEAD):
        cam = pair // NHEAD
        cores = g.strip_cores(pair)
        for k in range(CAM_T):
            g.items.setdefault(cores[k % len(cores)], []).append(pair * 16 + cam * CAM_T + k)
    return g


def _tg(w: torch.Tensor, x: Optional[torch.Tensor] = None) -> torch.Tensor:
    if x is not None:
        w = torch.cat([w.float(), x.float()], dim=0)
    return w_tiles(w.to(torch.bfloat16))


def _pad_pages(parts: List[torch.Tensor], tiles: int) -> torch.Tensor:
    x = torch.cat([p.reshape(-1, TILE, TILE) for p in parts], dim=0)
    assert x.shape[0] == tiles, (x.shape, tiles)
    pad = -(-tiles // PAGE_TILES) * PAGE_TILES - tiles
    if pad:
        x = torch.cat([x, torch.zeros(pad, TILE, TILE, dtype=x.dtype)], dim=0)
    return x


def _pack_arena(streams: Sequence[torch.Tensor]) -> torch.Tensor:
    tiles = torch.cat(list(streams), dim=0)
    n_pages = tiles.shape[0] // PAGE_TILES
    pb = -(-n_pages // 8)
    pad_pages = pb * 8 - n_pages
    if pad_pages:
        tiles = torch.cat([tiles, torch.zeros(pad_pages * PAGE_TILES, TILE, TILE, dtype=tiles.dtype)], dim=0)
    return (
        tiles.reshape(pb, 8, PAGE_TILES, TILE, TILE)
        .permute(1, 0, 2, 3, 4)
        .contiguous()
        .reshape(8, pb * PAGE_TILES, TILE, TILE)
    )


def _const_tiles(cams: int = 2) -> torch.Tensor:
    t = torch.zeros(N_CONST, TILE, TILE, dtype=torch.float32)
    t[0] = 1.0  # C_ONES
    t[1] = torch.eye(TILE)  # C_IDENT
    t[2][:, 0] = 1.0  # C_E0
    for q in range(4):
        t[3 + q][:, 8 * q : 8 * q + 8] = 1.0  # C_L0
        t[7 + q][8 * q, :] = 1.0 / 1024.0  # C_B0
    t[11][0, 0] = -1.0  # C_DM
    t[12][0, 1] = 1.0  # C_DS
    t[13] = torch.block_diag(*[torch.full((4, 4), 0.25)] * 8)  # C_G4
    if cams == 1:
        for p in range(4):
            for q in range(4):
                for tt in range(8):
                    t[14 + p * 4 + q][8 * q + tt, 4 * tt + p] = 1.0
    else:
        for p in range(4):
            for h in range(2):
                for i in range(2):
                    a = t[14 + (p * 2 + h) * 2 + i]
                    for m in range(16 * h, 16 * h + 16):
                        r = 4 * m + p - 64 * h - 32 * i
                        if 0 <= r < TILE:
                            a[m, r] = 1.0
    return t.reshape(1, 1, N_CONST * TILE, TILE).to(torch.bfloat16).contiguous()


def make_base_constants_tensor(device) -> Any:
    """3 bf16 constant tiles: [ONES, IDENT, ZERO]."""
    import ttnn

    t = torch.cat([torch.ones(TILE, TILE), torch.eye(TILE), torch.zeros(TILE, TILE)], dim=1).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 3 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class LingBotVisionProgram:
    """Persistent Stage 1 (``LBV2_VISION``) program for 1..3 cameras (24L Qwen3-VL-4B ViT + DeepStack)."""

    def __init__(
        self,
        device,
        weights: LingBotVLAv2FoldedWeights,
        preset: C.LingBotVLAv2CompiledPreset,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        self.preset = preset
        self.num_cameras = preset.num_cameras
        self.grid = (preset.grid_x, preset.grid_y)
        self.geo2 = _build_geo(*self.grid, cams=2)
        self.geo1 = _build_geo(*self.grid, cams=1)
        self.slots = SLOTS_DEFAULT
        self.fid = int(preset.mm_fidelity)

        self._noc: Dict[Core, Core] = {}
        for x in range(self.grid[0]):
            for y in range(self.grid[1]):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

        dram = ttnn.DRAM_MEMORY_CONFIG
        vw = weights.vision
        cols = self.geo2.cols

        # Pack and upload 8-bank bfp8 weight arenas (shared by both cams=2 and cams=1!)
        patch_t = _tg(vw["patch"])
        self.patch = registry.register(
            "lv/patch",
            upload_bank_striped_arena(
                device,
                _pack_arena([_pad_pages([patch_t[:, c.n0 : c.n0 + c.nx]], c.patch_tiles) for c in cols]),
                dtype=ttnn.bfloat8_b,
            ),
        )

        self.blocks = []
        for l, b in enumerate(vw["blocks"]):
            q, pr, f1, f2 = (
                _tg(b["qkv"], b["qkv_x"]),
                _tg(b["proj"], b["proj_x"]),
                _tg(b["fc1"], b["fc1_x"]),
                _tg(b["fc2"], b["fc2_x"]),
            )
            streams = []
            for col in cols:
                parts = [q[:, u * HD_T : (u + 1) * HD_T] for u in range(col.h0, col.h0 + col.nh)]
                parts.append(pr[:, col.n0 : col.n0 + col.nx])
                for fb in range(col.f0, col.f0 + col.nf):
                    parts.append(f1[:, fb : fb + 1])
                parts.append(f2[:, col.n0 : col.n0 + col.nx])
                streams.append(_pad_pages(parts, col.block_tiles))
            self.blocks.append(
                registry.register(
                    f"lv/blk_{l}", upload_bank_striped_arena(device, _pack_arena(streams), dtype=ttnn.bfloat8_b)
                )
            )

        self.mergers = []
        for d, m in enumerate(vw["mergers"]):
            mf1, mf2 = _tg(m["fc1"], m["fc1_x"]), _tg(m["fc2"], m["fc2_x"])
            streams = []
            for col in cols:
                parts = []
                for fb in range(col.f0, col.f0 + col.nf, MFB):
                    parts.append(mf1[:, fb : min(fb + MFB, col.f0 + col.nf)])
                parts.append(mf2[:, col.m0 : col.m0 + col.nm])
                streams.append(_pad_pages(parts, col.mrg_tiles))
            self.mergers.append(
                registry.register(
                    f"lv/mrg_{d}", upload_bank_striped_arena(device, _pack_arena(streams), dtype=ttnn.bfloat8_b)
                )
            )

        def up_tile(name: str, t: torch.Tensor, dt):
            return registry.register(
                name,
                ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
            )

        self.consts2 = up_tile("lv/consts2", _const_tiles(2), ttnn.bfloat16)
        self.consts1 = up_tile("lv/consts1", _const_tiles(1), ttnn.bfloat16)
        self.consts_base = registry.register("lv/consts_base", make_base_constants_tensor(device))
        self.posb = up_tile("lv/posb", vw["posb"].reshape(1, 1, 512, 1024).float().contiguous(), ttnn.float32)
        self.rope = up_tile("lv/rope", vw["rope"].reshape(1, 1, 256, 128).float().contiguous(), ttnn.float32)

        self.stage = registry.register(
            "lv/stage",
            ttnn.from_torch(
                torch.zeros(1, 1, 2 * NHU * (MT + 1), HD_T * 1024, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.mstage = registry.register(
            "lv/mstage",
            ttnn.allocate_tensor_on_device(ttnn.Shape([128, 4096]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram),
        )

        # Unified multi-camera output buffers: [num_cameras * 64, 2560] bf16 TILE!
        out_rows = self.num_cameras * C.TOKENS_PER_CAM
        self.img = registry.register(
            "lv/img",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([out_rows, C.VIS_OUT_HIDDEN]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.deep = [
            registry.register(
                f"lv/deep_{d}",
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape([out_rows, C.VIS_OUT_HIDDEN]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
                ),
            )
            for d in range(3)
        ]
        self._desc_cache: Dict[Tuple, Any] = {}

    def _rect(self, g: _Geometry) -> List[int]:
        x0, y0 = self._noc[(0, 0)]
        x1, y1 = self._noc[(g.gx - 1, g.gy - 1)]
        return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]

    def _core_args(self, g: _Geometry) -> Dict[Core, List[int]]:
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
            a[0], a[1], a[2], a[3] = idx, role, x, y
            a[4], a[5], a[6], a[7] = col.h0, col.nh, col.n0, col.nx
            a[8], a[9], a[10], a[11] = col.f0, col.nf, col.m0, col.nm
            a[12], a[13] = col.bpad, col.mpad
            its = g.items.get(idx, [])
            a[14] = len(its)
            for k, it in enumerate(its):
                a[15 + k] = it
            if pair is not None:
                sx, y0, y1 = g.strips[pair]
                a[18] = pair
                (a[19], a[20]), (a[21], a[22]) = self._noc[(sx, y0)], self._noc[(sx, y1)]
                a[23] = y1 - y0 + 1
                for k, yy in enumerate(range(y0, y1)):
                    a[44 + k] = self._noc[(sx, yy)][1]
            a[24], a[25] = self._noc[(x, 0)]
            a[26] = self._noc[(x, 1)][1]
            a[27] = self._noc[(x, NB - 1)][1]
            a[28] = self._noc[(0, y)][0]
            a[29] = self._noc[(g.gx - 1, y)][0]
            for yy in range(NB):
                a[30 + yy] = self._noc[(x, yy)][1]
            a[38], a[39] = g.page0(x, "block"), col.block_pages
            a[40], a[41] = g.page0(x, "mrg"), col.mrg_pages
            a[42], a[43] = g.page0(x, "patch"), col.patch_pages
            out[(x, y)] = a
        return out

    def _common_args(self, pix, cams: int, pix_row0: int, out_row0: int) -> List[int]:
        g = self.geo2 if cams == 2 else self.geo1
        c = [0] * N_COMMON_ARGS
        c[0:4] = self._rect(g)
        c[4] = g.n
        c[5], c[6] = self._noc[g.core(g.hub_idx)]
        c[7] = N_BLOCKS
        c[8] = f32_bits(C.VIS_LN_EPS)
        c[9] = int(self.stage.buffer_address())
        c[10] = int(pix.buffer_address())
        c[11] = int(self.posb.buffer_address())
        c[12] = int(self.rope.buffer_address())
        c[13] = int((self.consts2 if cams == 2 else self.consts1).buffer_address())
        c[14] = int(self.mstage.buffer_address())
        c[15] = int(self.img.buffer_address())
        for i in range(3):
            c[16 + i] = int(self.deep[i].buffer_address())
        c[19] = g.n_band
        c[20] = int(pix_row0)
        c[21] = int(out_row0)
        c[22] = int(self.patch.buffer_address())
        for i, a in enumerate(self.blocks):
            c[23 + i] = int(a.buffer_address())
        for i, a in enumerate(self.mergers):
            c[47 + i] = int(a.buffer_address())
        return c

    def _program(self, pix, cams: int, pix_row0: int, out_row0: int):
        import ttnn

        common = self._common_args(pix, cams, pix_row0, out_row0)
        key = (cams, tuple(common))
        if key in self._desc_cache:
            return self._desc_cache[key]

        g = self.geo2 if cams == 2 else self.geo1
        gx, gy = self.grid
        rb = g.rb
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        fmt = {"bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16, "fp32": ttnn.float32, "raw": ttnn.bfloat16}

        def _entry(specs, total):
            return (specs, total)

        def _t(i, f, n, u=False):
            p = T16 if f == "bf16" else T32
            return (((i, f, p, u),), n * p)

        table = [
            _entry(((CB_W, "bfp8", T8, False),), self.slots * PAGE_TILES * T8),
            _t(CB_INX, "bf16", rb * D_T),
            _entry(((CB_INF, "bfp8", T8, False), (CB_INA, "bf16", T16, False), (CB_PIX, "bf16", T16, False)), INF_CAP * T8),
            _t(CB_X, "fp32", rb * NX_MAX, True),
            _t(CB_STAT, "fp32", C_MAX),
            _t(CB_SUM, "fp32", 4),
            _t(CB_STO, "fp32", 1),
            _t(CB_TOT, "fp32", 1),
            _entry(((CB_MU, "fp32", T32, False), (CB_MU32, "fp32", T32, True)), N_MU * T32),
            _t(CB_EXT, "bf16", rb),
            _t(CB_N, "bf16", rb * NX_MAX),
            _t(CB_TAB, "fp32", rb * 4, True),
            _t(CB_OUT, "bf16", OUT_CAP),
            _entry(((CB_FO, "bfp8", T8, False),), 2 * FO_CAP * T8),
            _t(CB_CONST, "bf16", N_CONST),
            _t(CB_KK, "bf16", CAM_T * HD_T),
            _t(CB_VV, "bf16", CAM_T * HD_T),
            _t(CB_AQ, "bf16", 2 * HD_T),
            _entry(((CB_A32, "fp32", T32, True), (CB_AP, "fp32", T32, False), (CB_PB, "fp32", T32, True)), 2 * CAM_T * T32),
            _t(CB_S16, "bf16", CAM_T),
            _t(CB_M, "bf16", 1),
            _t(CB_MF, "fp32", 1, True),
            _entry(((CB_SYNC, "raw", SYNC_BYTES, False),), SYNC_BYTES),
            _t(CB_O32, "fp32", rb * NX_MAX),
        ]

        cbs = []
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for specs, total in table:
            fds = []
            for cb_id, f, page, unpack32 in specs:
                fds.append(
                    ttnn.CBFormatDescriptor(
                        buffer_index=cb_id, data_format=fmt[f], page_size=page if f != "raw" else total
                    )
                )
                if unpack32:
                    modes[cb_id] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cbs.append(ttnn.CBDescriptor(total_size=total, core_ranges=cores, format_descriptors=fds))

        ct = [gx, self.slots, *ttnn.TensorAccessorArgs(self.stage).get_compile_time_args()]
        args = self._core_args(g)
        rt = ttnn.RuntimeArgs()
        for x in range(gx):
            for y in range(gy):
                rt[x][y] = args[(x, y)]

        fid_enum = {0: ttnn.MathFidelity.LoFi, 2: ttnn.MathFidelity.HiFi2, 3: ttnn.MathFidelity.HiFi3, 4: ttnn.MathFidelity.HiFi4}[
            self.fid
        ]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid_enum,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [("LV_FID", str(self.fid))] + ([("LV_CAM1", "1")] if cams == 1 else [])
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=LV_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LV_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LV_KERNELS["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc_cache[key] = desc
        return desc

    def _io(self, pix) -> List:
        return [
            self.patch,
            *self.blocks,
            *self.mergers,
            self.consts2,
            self.consts1,
            self.posb,
            self.rope,
            self.stage,
            self.mstage,
            pix,
            self.img,
            *self.deep,
        ]

    def run(self, pix) -> None:
        """Run Stage 1 for all ``num_cameras`` (1..3) directly into ``self.img`` & ``self.deep[0..2]``."""
        import ttnn

        io = self._io(pix)
        if self.num_cameras == 1:
            ttnn.generic_op(io, self._program(pix, cams=1, pix_row0=0, out_row0=0))
        elif self.num_cameras == 2:
            ttnn.generic_op(io, self._program(pix, cams=2, pix_row0=0, out_row0=0))
        else:
            # 3 cameras: cameras 0+1 (cams=2, rows 0..3) + camera 2 (cams=1, rows 4..5) -> unified [192, 2560]!
            ttnn.generic_op(io, self._program(pix, cams=2, pix_row0=0, out_row0=0))
            ttnn.generic_op(io, self._program(pix, cams=1, pix_row0=16, out_row0=4))
