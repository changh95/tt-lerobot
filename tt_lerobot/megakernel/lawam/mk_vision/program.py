# SPDX-License-Identifier: Apache-2.0
"""The VISION program: weight arenas and constants uploaded once, the ``ttnn.generic_op`` program descriptor of one
vision tower (2 cameras x 256 patches).

``VisionMK(device, w)`` packs the folded weights (``arena.fold_vision``) into one patch arena, 24 block arenas and 4
merger arenas for the device grid (``device.compute_with_storage_grid_size()``: 12 x 10 ETH / 11 x 10 WORKER), and
uploads the constants (pos + b, rope tables, constant tiles), the q / k / v and merged-input staging and the debug /
profile buffers -- all persistent, allocated by the caller before any trace capture (``tt/model.py`` memory contract).
``run(pix, img, deep)`` enqueues the one program: it reads ``pix [2,1,256,768]`` bf16 and writes the shared bf16
``img`` / ``deep0..2 [1,1,128,2048]`` buffers the PREFIX reads.
"""

from __future__ import annotations

import os
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from . import arena as A
from . import geometry as G

KERNELS = {r: os.path.join(G.KDIR, f"mv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

#: opt-in precision presets (``VLA_JEPA_MV_PRESET``, '+'-separated; MK_LOG.md section 3.4): ``exp21`` = the 15-instruction
#: bf16-accurate exp_21f in the softmax, ``hifi3`` / ``hifi2`` = matmul fidelity. The default ("") is HiFi4 + the
#: precise fp32 exp (the ttnn baseline's choice).
PRESETS = {"exp21": {"defines": [("MV_EXP21", "1")]}, "hifi3": {"fidelity": "HiFi3"}, "hifi2": {"fidelity": "HiFi2"}}


def preset_options(preset: Optional[str] = None) -> Dict:
    preset = os.environ.get("VLA_JEPA_MV_PRESET", "") if preset is None else preset
    out = {"defines": [], "fidelity": "HiFi4", "preset": preset}
    for p in [x for x in preset.replace(",", "+").split("+") if x]:
        if p not in PRESETS:
            raise ValueError(f"VISION preset {p!r}: one of {sorted(PRESETS)}")
        out["defines"] += PRESETS[p].get("defines", [])
        out["fidelity"] = PRESETS[p].get("fidelity", out["fidelity"])
    return out


#: performance options (``VLA_JEPA_MV_OPT``, '+'-separated; ``none`` = the round-2 kernel; MK_LOG.md section 3.10):
#: kernel defines plus the weight-stream order they need. ``fc1p`` = fc1 with the rstd * GELU-tanh epilogue on the
#: pack thread (half-sync DST phase; bit-identical outputs); ``mrgx`` = each merger-band core reads 1 / C of its merged
#: row and multicasts it to the row (one DRAM read per row instead of C; bit-identical); ``attq`` = the BRISC lands
#: attention item k + 1's q / K / V before it ships item k (bit-identical); ``deep`` = a 16-page weight ring instead of
#: 12 (+64 KB of L1, 1,369 KB of CBs; the stream prefetches further into each barrier / gather stall: bit-identical;
#: round 4, MK_LOG.md 3.12). ``cam1`` (round 5 / Opt) = an odd camera (1 / 3-camera configurations) runs the 1-camera
#: program (``MV_CAM1``: one row tile per band, half the rows of the 2-camera program; its camera's outputs are the
#: 2-camera program's bit for bit) instead of a 2-camera run with a zero second camera; the 1-camera program's ring
#: is 24 pages. ``DEFAULT_OPT`` = the options that passed every gate.
OPTS = {"fc1p": {"defines": [("MV_FC1P", "1")], "arena": {"fc1p": True}},
        "mrgx": {"defines": [("MV_MRGX", "1")], "arena": {}},
        "attq": {"defines": [("MV_ATTQ", "1")], "arena": {}},
        "deep": {"defines": [], "arena": {}, "slots": 16},
        "cam1": {"defines": [], "arena": {}, "cam1": True}}
DEFAULT_OPT = "fc1p+mrgx+attq+cam1"


def opt_options(opt: Optional[str] = None) -> Dict:
    opt = os.environ.get("VLA_JEPA_MV_OPT", DEFAULT_OPT) if opt is None else opt
    opt = "" if opt.strip() in ("", "none") else opt
    out = {"defines": [], "arena": {}, "opt": opt, "slots": 12, "cam1": False}
    for p in [x for x in opt.replace(",", "+").split("+") if x]:
        if p not in OPTS:
            raise ValueError(f"VISION option {p!r}: one of {sorted(OPTS)} or 'none'")
        out["defines"] += OPTS[p]["defines"]
        out["arena"].update(OPTS[p]["arena"])
        out["slots"] = max(out["slots"], OPTS[p].get("slots", 12))
        out["cam1"] = out["cam1"] or OPTS[p].get("cam1", False)
    return out


#: weight-ring pages of the 1-camera program (MV_CAM1: 1,385 KB of CBs)
SLOTS_CAM1 = 24


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class VisionMK:
    def __init__(self, device, w: Dict, slots: Optional[int] = None, defines: Sequence[Tuple[str, str]] = (),
                 eps: float = 1e-6,
                 timings: Optional[Dict] = None, fidelity: Optional[str] = None,
                 preset: Optional[str] = None, opt: Optional[str] = None, slots1: Optional[int] = None):
        """``fidelity``: math fidelity of every matmul (default from the preset: ``HiFi4``, the baseline's choice); it
        sets both the TRISC's matmul define and the compute config, so the unpacker and the math thread agree.
        ``preset``: ``preset_options`` (None = ``VLA_JEPA_MV_PRESET``). ``opt``: ``opt_options`` (None =
        ``VLA_JEPA_MV_OPT``, else ``DEFAULT_OPT``). ``slots``: weight ring pages (None = the option's: 16 with
        ``deep``, else 12). ``slots1``: the 1-camera program's ring (None = :data:`SLOTS_CAM1`). ``self.cam1``: an
        odd camera runs the 1-camera program (option ``cam1``; ``run(..., cams=1)`` works either way)."""
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        g = device.compute_with_storage_grid_size()
        self.grid = (int(g.x), int(g.y))
        self.geo = G.build(*self.grid)
        self.geo1 = G.build(*self.grid, cams=1)
        po = preset_options(preset)
        self.preset = po["preset"]
        oo = opt_options(opt)
        self.opt = oo["opt"]
        self.slots = oo["slots"] if slots is None else int(slots)
        self.slots1 = SLOTS_CAM1 if slots1 is None else int(slots1)
        self.cam1 = bool(oo["cam1"])
        for sl, cams in ((self.slots, 2), (self.slots1, 1)):  # measured allocatable CB limit (MK_LOG 2.3)
            if G.cb_bytes(sl, cams) > 1408 * 1024:
                raise ValueError(f"{sl} ring pages ({cams} camera program): {G.cb_bytes(sl, cams)} B of CBs > 1408 KB")
        defines = list(defines) + po["defines"] + oo["defines"]
        fidelity = po["fidelity"] if fidelity is None else fidelity
        self.fidelity = fidelity
        fid = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}[fidelity]
        self.defines = list(defines) + ([("MV_FID", str(fid))] if fidelity != "HiFi4" else [])
        self.eps = eps
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.grid[0]):
            for y in range(self.grid[1]):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))
        for x in range(self.grid[0] - 1):  # logical order must be NoC order (rectangles map corner to corner)
            if self._noc[(x, 0)][0] >= self._noc[(x + 1, 0)][0]:
                raise RuntimeError("logical x order differs from NoC x order")
        for y in range(self.grid[1] - 1):
            if self._noc[(0, y)][1] >= self._noc[(0, y + 1)][1]:
                raise RuntimeError("logical y order differs from NoC y order")
        dram = ttnn.DRAM_MEMORY_CONFIG
        up_rm = lambda t: ttnn.from_torch(t.reshape(1, 1, *t.shape), dtype=ttnn.bfloat16,  # noqa: E731
                                          layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram)
        geo = self.geo
        tp = [0.0, 0.0]

        def packed(fn, *args):  # pack on the host, then upload (timed separately)
            ta = time.perf_counter()
            t = fn(*args)
            tb = time.perf_counter()
            d = up_rm(t)
            tp[0] += tb - ta
            tp[1] += time.perf_counter() - tb
            return d

        self.patch = packed(lambda: A.arena([A.patch_stream(w, c) for c in geo.cols]))
        self.blocks = [packed(A.block_arena, b, geo, oo["arena"].get("fc1p", False)) for b in w["blocks"]]
        self.mergers = [packed(A.mrg_arena, m, geo) for m in w["mergers"]]
        t1 = time.perf_counter()
        tile = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device,  # noqa: E731
                                             memory_config=dram)
        self.consts = tile(A.untilize(A.const_tiles()).reshape(1, 1, -1, 32).float(), ttnn.bfloat16)
        self.consts1 = tile(A.untilize(A.const_tiles(1)).reshape(1, 1, -1, 32).float(), ttnn.bfloat16)
        self.posb = tile(w["posb"].reshape(1, 1, 512, 1024).float(), ttnn.float32)
        self.rope = tile(w["rope"].reshape(1, 1, 256, 128).float(), ttnn.float32)
        # q / k / v staging: page (parity, head unit, row tile) = its 2 tiles (4 KB), both block parities
        self.stage = ttnn.from_torch(torch.zeros(1, 1, 2 * G.NHU * G.MT, G.HD_T * 1024, dtype=torch.bfloat16),
                                     dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
                                     memory_config=dram)
        self.mstage = tile(torch.zeros(1, 1, 128, 4096), ttnn.bfloat16)
        self.xdump = tile(torch.zeros(1, 1, 512, 1024), ttnn.float32)
        n = self.grid[0] * self.grid[1]
        self.prof = ttnn.from_torch(torch.zeros(1, 1, n, G.PROF_WORDS, dtype=torch.int32), dtype=ttnn.uint32,
                                    layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram)
        self.arena_bytes = (geo.pages_total("patch") + G.N_BLOCKS * geo.pages_total("block")
                            + G.N_MRG * geo.pages_total("mrg")) * G.PAGE_TILES * G.T16
        if timings is not None:
            timings["mk_vision_pack_upload_s"] = t1 - t0
            timings["mk_vision_pack_s"], timings["mk_vision_upload_s"] = tp
            timings["mk_vision_consts_s"] = time.perf_counter() - t1
        self._desc: Dict[Tuple, object] = {}

    # ------------------------------------------------------------------ args
    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def persistent(self) -> List:
        return [self.patch, *self.blocks, *self.mergers, self.consts, self.posb, self.rope, self.stage, self.mstage,
                self.xdump, self.prof, self.consts1]

    def common_args(self, pix, img, deep, n_blocks: int, dump: bool, cams: int = 2) -> List[int]:
        g = self.geo if cams == 2 else self.geo1
        c = [0] * G.N_COMMON_ARGS
        c[G.C_ALL_X0:G.C_ALL_Y1 + 1] = G.rect_of(g, self.noc)
        c[G.C_N_ALL] = g.n
        c[G.C_HUB_X], c[G.C_HUB_Y] = self.noc(g.core(g.hub_idx))
        c[G.C_NL] = int(n_blocks)
        c[G.C_DUMP] = int(bool(dump))
        c[G.C_EPS] = f32_bits(self.eps)
        c[G.C_STAGE] = self.stage.buffer_address()
        c[G.C_PIX] = pix.buffer_address()
        c[G.C_POSB] = self.posb.buffer_address()
        c[G.C_ROPE] = self.rope.buffer_address()
        c[G.C_CONST] = (self.consts if cams == 2 else self.consts1).buffer_address()
        c[G.C_MSTAGE] = self.mstage.buffer_address()
        c[G.C_IMG] = img.buffer_address()
        for i in range(3):
            c[G.C_DEEP0 + i] = deep[i].buffer_address()
        c[G.C_XDUMP] = self.xdump.buffer_address()
        c[G.C_PROF] = self.prof.buffer_address()
        c[G.C_NBAND] = g.n_band
        c[G.C_PARENA] = self.patch.buffer_address()
        for i, a in enumerate(self.blocks):
            c[G.C_BARENA0 + i] = a.buffer_address()
        for i, a in enumerate(self.mergers):
            c[G.C_MARENA0 + i] = a.buffer_address()
        return c

    def program(self, pix, img, deep, n_blocks: int = G.N_BLOCKS, dump: bool = False, cams: int = 2):
        import ttnn

        common = self.common_args(pix, img, deep, n_blocks, dump, cams)
        key = (cams, tuple(common))
        if key in self._desc:
            return self._desc[key]
        g = self.geo if cams == 2 else self.geo1
        slots = self.slots if cams == 2 else self.slots1
        gx, gy = self.grid
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        fmt = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32, "raw": ttnn.bfloat16}
        cbs = []
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cb in G.cb_table(slots, cams):
            fds = []
            for cb_id, f, page, unpack32 in cb.cb_ids:
                fds.append(ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=fmt[f],
                                                   page_size=page if f != "raw" else cb.total_bytes))
                if unpack32:
                    modes[cb_id] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cbs.append(ttnn.CBDescriptor(total_size=cb.total_bytes, core_ranges=cores, format_descriptors=fds))
        ct = [gx, slots]
        assert len(ct) == G.CT_ACC0
        ct += list(ttnn.TensorAccessorArgs(self.stage).get_compile_time_args())
        args = G.core_args(g, self.noc)
        rt = ttnn.RuntimeArgs()
        for x in range(gx):
            for y in range(gy):
                rt[x][y] = args[(x, y)]
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, self.fidelity), fp32_dest_acc_en=True,
                                          dst_full_sync_en=True, math_approx_mode=False)
        cc.unpack_to_dest_mode = modes
        defines = [("MV_N_RT_ARGS", str(G.N_RT_ARGS))] + self.defines + ([("MV_CAM1", "1")] if cams == 1 else [])
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(kernel_source=KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                                  compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                                  config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)),
            ttnn.KernelDescriptor(kernel_source=KERNELS["brisc"], source_type=fp, core_ranges=cores,
                                  compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                                  config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)),
            ttnn.KernelDescriptor(kernel_source=KERNELS["trisc"], source_type=fp, core_ranges=cores,
                                  compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                                  config=cc),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, pix, img, deep, n_blocks: int = G.N_BLOCKS, dump: bool = False, cams: int = 2):
        """Enqueue the VISION program (one ``generic_op``); writes ``img`` / ``deep`` (all 24 blocks) or the x dump.
        ``cams=1``: the 1-camera program (MV_CAM1) on camera 0 of ``pix`` (rows 0..255); it writes rows 0..63 of
        ``img`` / ``deep`` (merged tokens of camera 0) and leaves rows 64..127 untouched."""
        import ttnn

        io = [*self.persistent(), pix, img, *deep]
        ttnn.generic_op(io, self.program(pix, img, deep, n_blocks, dump, cams))
        return img

    def read_prof(self) -> torch.Tensor:
        import ttnn

        n = self.grid[0] * self.grid[1]
        return ttnn.to_torch(self.prof).reshape(n, G.PROF_WORDS).to(torch.int64) & 0xFFFFFFFF

    def read_xdump(self) -> torch.Tensor:
        import ttnn

        return ttnn.to_torch(self.xdump).float().reshape(512, 1024)
