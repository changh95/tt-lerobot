# SPDX-License-Identifier: Apache-2.0
"""LaWAM DINOV3 persistent ``ttnn.generic_op`` megakernel: 11L DINOv3 ViT-B/16 -> ``h_t [1, 1, 256, 768]`` bf16."""

from __future__ import annotations

import os
import struct
import time
from typing import Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import upload_bank_striped_arena

from ..config import DINOV3_EPS
from . import arena as A
from . import geometry as G

KERNELS = {r: os.path.join(G.KDIR, f"dv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class DINOv3MK:
    def __init__(self, device, w: Dict, *, slots: int = 24, eps: float = DINOV3_EPS, fidelity: str = "HiFi2", timings: Optional[Dict[str, float]] = None):
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        g = device.compute_with_storage_grid_size()
        self.grid = (int(g.x), int(g.y))
        self.geo = G.build(*self.grid)
        self.slots = int(slots)
        self.eps = float(eps)
        self.fidelity = str(fidelity)

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.grid[0]):
            for y in range(self.grid[1]):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

        dram = ttnn.DRAM_MEMORY_CONFIG
        tile = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)

        self.patch = upload_bank_striped_arena(device, A.arena([A.patch_stream(w, c) for c in self.geo.cols]), dtype=ttnn.bfloat8_b)
        self.blocks = [upload_bank_striped_arena(device, A.block_arena(b, self.geo), dtype=ttnn.bfloat8_b) for b in w["blocks"]]
        self.consts = tile(A.untilize(A.const_tiles()).reshape(1, 1, -1, 32).float(), ttnn.bfloat16)
        self.posb = tile(w["posb"].reshape(1, 1, 288, 768).float(), ttnn.float32)
        self.rope = tile(w["rope"].reshape(1, 1, 288, 128).float(), ttnn.float32)
        self.stage = ttnn.from_torch(
            torch.zeros(1, 1, 2 * G.NHU * G.M, G.HD_T * 1024, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram,
        )
        self._desc: Dict[Tuple, object] = {}
        if timings is not None:
            timings["mk_dinov3_init_s"] = time.perf_counter() - t0

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def persistent(self) -> List:
        return [self.patch, *self.blocks, self.consts, self.posb, self.rope, self.stage]

    def common_args(self, pix, ht, n_blocks: int = G.N_BLOCKS) -> List[int]:
        g = self.geo
        c = [0] * G.N_COMMON_ARGS
        c[G.C_ALL_X0:G.C_ALL_Y1 + 1] = G.rect_of(g, self.noc)
        c[G.C_N_ALL] = g.n
        c[G.C_HUB_X], c[G.C_HUB_Y] = self.noc(g.core(g.hub_idx))
        c[G.C_NL] = int(n_blocks)
        c[G.C_EPS] = f32_bits(self.eps)
        c[G.C_STAGE] = self.stage.buffer_address()
        c[G.C_PIX] = pix.buffer_address()
        c[G.C_POSB] = self.posb.buffer_address()
        c[G.C_ROPE] = self.rope.buffer_address()
        c[G.C_CONST] = self.consts.buffer_address()
        c[G.C_HT] = ht.buffer_address()
        c[G.C_NBAND] = g.n_band
        c[G.C_PARENA] = self.patch.buffer_address()
        for i, a in enumerate(self.blocks):
            c[G.C_BARENA0 + i] = a.buffer_address()
        return c

    def program(self, pix, ht, n_blocks: int = G.N_BLOCKS):
        import ttnn

        common = self.common_args(pix, ht, n_blocks)
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]
        gx, gy = self.grid
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        fmt = {"bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16, "fp32": ttnn.float32, "raw": ttnn.bfloat16}
        cbs = []
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cb in G.cb_table(self.slots):
            fds = []
            for cb_id, f, page, unpack32 in cb.cb_ids:
                fds.append(ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=fmt[f],
                                                   page_size=page if f != "raw" else cb.total_bytes))
                if unpack32:
                    modes[cb_id] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cbs.append(ttnn.CBDescriptor(total_size=cb.total_bytes, core_ranges=cores, format_descriptors=fds))
        ct = [gx, self.slots]
        assert len(ct) == G.CT_ACC0
        ct += list(ttnn.TensorAccessorArgs(self.stage).get_compile_time_args())
        args = G.core_args(self.geo, self.noc)
        rt = ttnn.RuntimeArgs()
        for x in range(gx):
            for y in range(gy):
                rt[x][y] = args[(x, y)]
        fid_map = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, self.fidelity), fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
        )
        cc.unpack_to_dest_mode = modes
        defines = [("DV_N_RT_ARGS", str(G.N_RT_ARGS)), ("DV_FID", str(fid_map[self.fidelity]))]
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

    def run(self, pix, ht, n_blocks: int = G.N_BLOCKS):
        import ttnn

        io = [*self.persistent(), pix, ht]
        ttnn.generic_op(io, self.program(pix, ht, n_blocks))
        return ht
