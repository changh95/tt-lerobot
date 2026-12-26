# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (GR00T_VISION) persistent ``ttnn.generic_op`` megakernel launcher (8-bank bfp8)."""

from __future__ import annotations

import os
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import kernel_source_digest, upload_bank_striped_arena

from . import arena as A
from . import geometry as G

KERNELS = {r: os.path.join(G.KDIR, f"gv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}
KERNELS_LIBERO = {r: os.path.join(G.KDIR_LIBERO, f"gv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}
SLOTS_DEFAULT = 23


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class VisionMK:
    def __init__(
        self,
        device,
        w: Dict,
        *,
        layout: str = "droid",
        slots: int = SLOTS_DEFAULT,
        eps: float = 1e-6,
        fidelity: str = "HiFi2",
        mlp_fidelity: str = "HiFi2",
        defines: Sequence[Tuple[str, str]] = (),
        timings: Optional[Dict[str, float]] = None,
    ):
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        self.layout = str(layout)
        self.is_libero = self.layout in ("libero_sim", "libero")
        self._D = G.D_LIB if self.is_libero else G.D
        self._kdir = G.KDIR_LIBERO if self.is_libero else G.KDIR
        self._kernels = KERNELS_LIBERO if self.is_libero else KERNELS
        d = self._D

        g = device.compute_with_storage_grid_size()
        self.grid = (int(g.x), int(g.y))
        self.geo = G.build_libero(*self.grid) if self.is_libero else G.build(*self.grid)
        self.slots = int(slots)
        cb_sz = G.cb_bytes_libero(self.slots) if self.is_libero else G.cb_bytes(self.slots)
        if cb_sz > 1380 * 1024:
            raise ValueError(f"GR00T_VISION CBs {cb_sz} B > 1380 KB (slots={self.slots})")
        self.fidelity = str(fidelity)
        self.mlp_fidelity = str(mlp_fidelity)
        fid_map = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
        self.defines = list(defines) + [
            ("GV_FID", str(fid_map[self.fidelity])),
            ("GV_MLP_FID", str(fid_map[self.mlp_fidelity])),
        ]
        self.eps = float(eps)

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
            d_t = upload_bank_striped_arena(device, t, dtype=ttnn.bfloat8_b)
            tp[0] += tb - ta
            tp[1] += time.perf_counter() - tb
            return d_t

        self.patch = packed(lambda: A.arena([A.patch_stream(w, c) for c in geo.cols]))
        self.blocks = [packed(A.block_arena, b, geo) for b in w["blocks"]]
        self.mergers = [packed(A.mrg_arena, m, geo) for m in w["mergers"]]

        tile = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        self.consts = tile(A.untilize(A.const_tiles(defs=d)).reshape(1, 1, -1, 32).float(), ttnn.bfloat16)
        self.ln_tbl = tile(A.block_ln_table(w["block_lns"], geo).reshape(1, 1, -1, 32), ttnn.bfloat16)
        self.posb = tile(w["posb"].reshape(1, 1, d["MT"] * 32, 1024).float(), ttnn.float32)
        self.rope = tile(w["rope"].reshape(1, 1, d["IMG_T"] * 32, 128).to(torch.bfloat16), ttnn.bfloat16)
        self.stage = ttnn.from_torch(
            torch.zeros(1, 1, 2 * d["NHU"] * (d["MT"] + 1), d["HD_T"] * G.T8 // 2, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=dram,
        )
        self.mstage = tile(torch.zeros(1, 1, d["MM_T"] * 32, 4096), ttnn.bfloat16)
        self.mfstage = tile(torch.zeros(1, 1, d["MM_T"] * 32, 4096), ttnn.bfloat8_b)
        self.xdump = tile(torch.zeros(1, 1, d["MT"] * 32, 1024), ttnn.float32)

        self.arena_bytes = (
            geo.pages_total("patch") + d["N_BLOCKS"] * geo.pages_total("block") + d["N_MRG"] * geo.pages_total("mrg")
        ) * d["PAGE_TILES"] * G.T8
        if timings is not None:
            timings["mk_vision_pack_s"] = tp[0]
            timings["mk_vision_upload_s"] = tp[1]
            timings["mk_vision_init_s"] = time.perf_counter() - t0
        self._desc: Dict[Tuple, object] = {}

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def persistent(self) -> List:
        return [
            self.patch,
            *self.blocks,
            *self.mergers,
            self.consts,
            self.ln_tbl,
            self.posb,
            self.rope,
            self.stage,
            self.mstage,
            self.mfstage,
            self.xdump,
        ]

    def common_args(self, pix, img, deep, n_blocks: int, dump: bool) -> List[int]:
        g = self.geo
        d = self._D
        c = [0] * d["N_COMMON_ARGS"]
        c[d["C_ALL_X0"] : d["C_ALL_Y1"] + 1] = G.rect_of(g, self.noc)
        c[d["C_N_ALL"]] = g.n
        c[d["C_HUB_X"]], c[d["C_HUB_Y"]] = self.noc(g.core(g.hub_idx))
        c[d["C_NL"]] = int(n_blocks)
        c[d["C_DUMP"]] = int(bool(dump))
        c[d["C_EPS"]] = f32_bits(self.eps)
        c[d["C_STAGE"]] = self.stage.buffer_address()
        c[d["C_PIX"]] = pix.buffer_address()
        c[d["C_POSB"]] = self.posb.buffer_address()
        c[d["C_ROPE"]] = self.rope.buffer_address()
        c[d["C_CONST"]] = self.consts.buffer_address()
        c[d["C_MSTAGE"]] = self.mstage.buffer_address()
        c[d["C_MFSTAGE"]] = self.mfstage.buffer_address()
        c[d["C_IMG"]] = img.buffer_address()
        for i in range(3):
            c[d["C_DEEP0"] + i] = deep[i].buffer_address()
        c[d["C_XDUMP"]] = self.xdump.buffer_address()
        c[d["C_PARENA"]] = self.patch.buffer_address()
        for i, a in enumerate(self.blocks):
            c[d["C_BARENA0"] + i] = a.buffer_address()
        for i, a in enumerate(self.mergers):
            c[d["C_MARENA0"] + i] = a.buffer_address()
        c[d["C_LN"]] = self.ln_tbl.buffer_address()
        if "C_NBAND" in d:
            c[d["C_NBAND"]] = g.gx * d["NB"]
        return c

    def program(self, pix, img, deep, n_blocks: int = G.N_BLOCKS, dump: bool = False):
        import ttnn

        d = self._D
        common = self.common_args(pix, img, deep, n_blocks, dump)
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]
        g = self.geo
        gx, gy = self.grid
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        fmt = {"bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16, "fp32": ttnn.float32, "raw": ttnn.bfloat16}
        cbs = []
        modes = [ttnn.UnpackToDestMode.Default] * 64
        tbl = G.cb_table_libero(self.slots) if self.is_libero else G.cb_table(self.slots)
        for cb in tbl:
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

        ct = [gx, self.slots]
        assert len(ct) == d["CT_ACC0"]
        ct += list(ttnn.TensorAccessorArgs(self.stage).get_compile_time_args())
        args = G.core_args_libero(g, self.noc) if self.is_libero else G.core_args(g, self.noc)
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
        kver = kernel_source_digest(
            [os.path.join(self._kdir, "gv_defs.hpp"), os.path.join(self._kdir, "gv_dm.hpp"), *self._kernels.values()]
        )
        defines = [("GV_N_RT_ARGS", str(d["N_RT_ARGS"])), ("GV_KVER", f"0x{kver[:8]}")] + self.defines
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=self._kernels["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=self._kernels["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=self._kernels["trisc"],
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
        self._desc[key] = desc
        return desc

    def run(self, pix, img, deep, n_blocks: int = G.N_BLOCKS, dump: bool = False):
        import ttnn

        io = [*self.persistent(), pix, img, *deep]
        ttnn.generic_op(io, self.program(pix, img, deep, n_blocks, dump))
        return img
