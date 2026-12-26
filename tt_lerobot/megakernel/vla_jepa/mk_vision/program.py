# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (VISION) persistent ``ttnn.generic_op`` megakernel: 8-bank bfp8 Qwen3-VL-2B 24L ViT + DeepStack."""

from __future__ import annotations

import os
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import upload_bank_striped_arena

from . import arena as A
from . import geometry as G

KERNELS = {r: os.path.join(G.KDIR, f"mv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

OPTS = {
    "fc1p": {"defines": [("MV_FC1P", "1")], "arena": {"fc1p": True}},
    "mrgx": {"defines": [("MV_MRGX", "1")], "arena": {}},
    "attq": {"defines": [("MV_ATTQ", "1")], "arena": {}},
    "cam1": {"defines": [], "arena": {}, "cam1": True},
}
DEFAULT_OPT = "fc1p+mrgx+attq+cam1"
SLOTS_DEFAULT = 40
SLOTS_CAM1 = 40


def opt_options(opt: Optional[str] = None) -> Dict:
    opt = DEFAULT_OPT if opt is None else opt
    opt = "" if opt.strip() in ("", "none") else opt
    out = {"defines": [], "arena": {}, "opt": opt, "slots": SLOTS_DEFAULT, "cam1": False}
    for p in [x for x in opt.replace(",", "+").split("+") if x]:
        if p not in OPTS:
            raise ValueError(f"VISION option {p!r}: one of {sorted(OPTS)} or 'none'")
        out["defines"] += OPTS[p]["defines"]
        out["arena"].update(OPTS[p]["arena"])
        out["cam1"] = out["cam1"] or OPTS[p].get("cam1", False)
    return out


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class VisionMK:
    def __init__(
        self,
        device,
        w: Dict,
        *,
        slots: Optional[int] = None,
        defines: Sequence[Tuple[str, str]] = (),
        eps: float = 1e-6,
        timings: Optional[Dict[str, float]] = None,
        fidelity: str = "HiFi2",
        opt: Optional[str] = None,
        slots1: Optional[int] = None,
    ):
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        g = device.compute_with_storage_grid_size()
        self.grid = (int(g.x), int(g.y))
        self.geo = G.build(*self.grid)
        self.geo1 = G.build(*self.grid, cams=1)
        oo = opt_options(opt)
        self.opt = oo["opt"]
        self.slots = oo["slots"] if slots is None else int(slots)
        self.slots1 = SLOTS_CAM1 if slots1 is None else int(slots1)
        self.cam1 = bool(oo["cam1"])
        for sl, cams in ((self.slots, 2), (self.slots1, 1)):
            if G.cb_bytes(sl, cams) > 1380 * 1024:
                raise ValueError(f"{sl} ring pages ({cams} cam): {G.cb_bytes(sl, cams)} B > 1380 KB")
        self.fidelity = str(fidelity)
        fid = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}[self.fidelity]
        self.defines = list(defines) + oo["defines"] + [("MV_FID", str(fid))]
        self.eps = eps

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.grid[0]):
            for y in range(self.grid[1]):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

        dram = ttnn.DRAM_MEMORY_CONFIG
        geo = self.geo
        tp = [0.0, 0.0]

        def packed(fn, *args):
            ta = time.perf_counter()
            t = fn(*args)
            tb = time.perf_counter()
            d = upload_bank_striped_arena(device, t, dtype=ttnn.bfloat8_b)
            tp[0] += tb - ta
            tp[1] += time.perf_counter() - tb
            return d

        self.patch = packed(lambda: A.arena([A.patch_stream(w, c) for c in geo.cols]))
        self.blocks = [packed(A.block_arena, b, geo, oo["arena"].get("fc1p", False)) for b in w["blocks"]]
        self.mergers = [packed(A.mrg_arena, m, geo) for m in w["mergers"]]
        t1 = time.perf_counter()

        tile = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        self.consts = tile(A.untilize(A.const_tiles()).reshape(1, 1, -1, 32).float(), ttnn.bfloat16)
        self.consts1 = tile(A.untilize(A.const_tiles(1)).reshape(1, 1, -1, 32).float(), ttnn.bfloat16)
        self.posb = tile(w["posb"].reshape(1, 1, 512, 1024).float(), ttnn.float32)
        self.rope = tile(w["rope"].reshape(1, 1, 256, 128).float(), ttnn.float32)
        self.stage = ttnn.from_torch(
            torch.zeros(1, 1, 2 * G.NHU * (G.MT + 1), G.HD_T * 1024, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram,
        )
        self.mstage = tile(torch.zeros(1, 1, 128, 4096), ttnn.bfloat16)
        self.xdump = tile(torch.zeros(1, 1, 512, 1024), ttnn.float32)
        n = self.grid[0] * self.grid[1]
        self.prof = ttnn.from_torch(
            torch.zeros(1, 1, n, G.PROF_WORDS, dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram,
        )
        self.arena_bytes = (
            geo.pages_total("patch") + G.N_BLOCKS * geo.pages_total("block") + G.N_MRG * geo.pages_total("mrg")
        ) * G.PAGE_TILES * G.T8
        if timings is not None:
            timings["mk_vision_pack_s"] = tp[0]
            timings["mk_vision_upload_s"] = tp[1]
            timings["mk_vision_init_s"] = time.perf_counter() - t0
        self._desc: Dict[Tuple, object] = {}

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def persistent(self) -> List:
        return [
            self.patch, *self.blocks, *self.mergers, self.consts, self.posb, self.rope,
            self.stage, self.mstage, self.xdump, self.prof, self.consts1,
        ]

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
        fmt = {"bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16, "fp32": ttnn.float32, "raw": ttnn.bfloat16}
        cbs = []
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cb in G.cb_table(slots, cams):
            fds = []
            for cb_id, f, page, unpack32 in cb.cb_ids:
                fds.append(
                    ttnn.CBFormatDescriptor(
                        buffer_index=cb_id, data_format=fmt[f], page_size=page if f != "raw" else cb.total_bytes
                    )
                )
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
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, self.fidelity),
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes
        defines = [("MV_N_RT_ARGS", str(G.N_RT_ARGS))] + self.defines + ([("MV_CAM1", "1")] if cams == 1 else [])
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["ncrisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["brisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["trisc"], source_type=fp, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, common_runtime_args=common, defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        self._desc[key] = desc
        return desc

    def run(self, pix, img, deep, n_blocks: int = G.N_BLOCKS, dump: bool = False, cams: int = 2):
        import ttnn

        io = [*self.persistent(), pix, img, *deep]
        ttnn.generic_op(io, self.program(pix, img, deep, n_blocks, dump, cams))
        return img
