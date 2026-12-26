# SPDX-License-Identifier: Apache-2.0
"""Stage 2B (GR00T_ADAPTER) persistent ``ttnn.generic_op`` megakernel launcher (8-bank bfp8)."""

from __future__ import annotations

import os
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import kernel_source_digest, upload_bank_striped_arena

from ..config import GR00TN17LayoutSpec, LAYOUT_DROID
from ..preprocess import build_adapter_gather_local
from . import arena as A
from . import geometry as G

KDIR_LIBERO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels_libero")
KERNELS = {r: os.path.join(G.KDIR, f"ga_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}
KERNELS_LIBERO = {r: os.path.join(KDIR_LIBERO, f"ga_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}
SLOTS_DEFAULT = 48


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class AdapterMK:
    def __init__(
        self,
        device,
        w: Dict,
        *,
        layout_spec: GR00TN17LayoutSpec = LAYOUT_DROID,
        slots: int = SLOTS_DEFAULT,
        eps: float = 1e-5,
        fidelity: str = "HiFi2",
        mlp_fidelity: str = "LoFi",
        defines: Sequence[Tuple[str, str]] = (),
        timings: Optional[Dict[str, float]] = None,
    ):
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        self.layout_spec = layout_spec
        self.is_libero = layout_spec.layout == "libero_sim"
        self._kdir = KDIR_LIBERO if self.is_libero else G.KDIR
        self._kernels = KERNELS_LIBERO if self.is_libero else KERNELS
        g = device.compute_with_storage_grid_size()
        self.grid = (int(g.x), int(g.y))
        self.geo = G.build(*self.grid)
        self.slots = int(slots)
        if G.cb_bytes(self.slots) > G.CB_LIMIT:
            raise ValueError(f"GR00T_ADAPTER CBs {G.cb_bytes(self.slots)} B > {G.CB_LIMIT} (slots={self.slots})")
        self.fidelity = str(fidelity)
        self.mlp_fidelity = str(mlp_fidelity)
        fid_map = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
        self.defines = list(defines) + [
            ("GA_FID", str(fid_map[self.fidelity])),
            ("GA_MLP_FID", str(fid_map[self.mlp_fidelity])),
        ]
        self.eps = float(eps)

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.grid[0]):
            for y in range(self.grid[1]):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.blocks = [upload_bank_striped_arena(device, A.block_arena(b, self.geo), dtype=ttnn.bfloat8_b) for b in w["blocks"]]
        self.img_kv_arenas = [upload_bank_striped_arena(device, A.kv_arena(e, self.geo), dtype=ttnn.bfloat8_b) for e in w["img_kv"]]
        self.txt_kv_arenas = [upload_bank_striped_arena(device, A.kv_arena(e, self.geo), dtype=ttnn.bfloat8_b) for e in w["txt_kv"]]
        t1 = time.perf_counter()

        up_tiles = lambda t, dt: ttnn.from_torch(
            A.untilize(t).reshape(1, 1, -1, 32), dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        )
        self.vlln = up_tiles(A.vlln_table(w["vlln"]), ttnn.float32)
        self.consts = up_tiles(A.const_tiles().float(), ttnn.bfloat16)

        self.img_v0, img_p, self.txt_src, txt_p = build_adapter_gather_local(self.layout_spec, txt_src_n=G.TXT_SRC_N)
        assert len(self.txt_src) == G.TXT_SRC_N
        self.img_p = ttnn.from_torch(
            img_p.reshape(1, 1, self.layout_spec.img_m_tiles * 32, 64).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        self.txt_p = ttnn.from_torch(
            txt_p.reshape(1, 1, G.TXT_M * 32, G.TXT_SRC_N * 32).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        stage_m = G.MT | 1
        self.stage = ttnn.from_torch(
            torch.zeros(1, 1, 2 * G.NHU * stage_m, G.STAGE_PAGE // 2, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=dram,
        )
        self.xdump = ttnn.from_torch(
            torch.zeros(1, 1, G.MT * 32, 2048),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        self.arena_bytes = (
            G.N_BLOCKS * self.geo.pages_total("block")
            + (G.N_IMG_CROSS + G.N_TXT_CROSS) * self.geo.pages_total("kv")
        ) * G.PAGE_TILES * G.T8
        if timings is not None:
            timings["mk_adapter_pack_upload_s"] = t1 - t0
            timings["mk_adapter_init_s"] = time.perf_counter() - t0
        self._desc: Dict[Tuple, object] = {}

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def persistent(self) -> List:
        return [
            *self.blocks,
            *self.img_kv_arenas,
            *self.txt_kv_arenas,
            self.vlln,
            self.consts,
            self.img_p,
            self.txt_p,
            self.stage,
            self.xdump,
        ]

    def common_args(self, in_bf, vl_mask, vl_out, kv_img, kv_txt, n_blocks: int = G.N_BLOCKS, dump: bool = False) -> List[int]:
        g = self.geo
        c = [0] * G.N_COMMON_ARGS
        c[G.C_ALL_X0 : G.C_ALL_Y1 + 1] = G.rect_of(g, self.noc)
        c[G.C_N_ALL] = g.n
        c[G.C_HUB_X], c[G.C_HUB_Y] = self.noc(g.core(g.hub_idx))
        c[G.C_NL] = int(n_blocks)
        c[G.C_DUMP] = int(bool(dump))
        c[G.C_EPS] = f32_bits(self.eps)
        c[G.C_NBAND] = g.n_band
        c[G.C_STAGE] = self.stage.buffer_address()
        c[G.C_IN_BF] = in_bf.buffer_address()
        c[G.C_VL] = vl_out.buffer_address()
        c[G.C_VLMASK] = vl_mask.buffer_address()
        c[G.C_VLLN] = self.vlln.buffer_address()
        c[G.C_CONST] = self.consts.buffer_address()
        c[G.C_IMGP] = self.img_p.buffer_address()
        c[G.C_TXTP] = self.txt_p.buffer_address()
        c[G.C_KV_IMG] = kv_img.buffer_address()
        c[G.C_KV_TXT] = kv_txt.buffer_address()
        c[G.C_XDUMP] = self.xdump.buffer_address()
        for i, vt in enumerate(self.txt_src):
            c[G.C_TXTSRC0 + i] = int(vt)
        for i, a in enumerate(self.blocks):
            c[G.C_BARENA0 + i] = a.buffer_address()
        for i, a in enumerate(self.img_kv_arenas):
            c[G.C_IARENA0 + i] = a.buffer_address()
        for i, a in enumerate(self.txt_kv_arenas):
            c[G.C_TARENA0 + i] = a.buffer_address()
        return c

    def program(self, in_bf, vl_mask, vl_out, kv_img, kv_txt, n_blocks: int = G.N_BLOCKS, dump: bool = False):
        import ttnn

        common = self.common_args(in_bf, vl_mask, vl_out, kv_img, kv_txt, n_blocks, dump)
        key = tuple(common)
        if key in self._desc:
            return self._desc[key]
        g = self.geo
        gx, gy = self.grid
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        fmt = {"bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16, "fp32": ttnn.float32, "raw": ttnn.bfloat16}
        cbs = []
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cb in G.cb_table(self.slots):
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
        assert len(ct) == G.CT_ACC0
        ct += list(ttnn.TensorAccessorArgs(self.stage).get_compile_time_args())
        args = G.core_args(g, self.noc, self.img_v0)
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
            [os.path.join(self._kdir, "ga_defs.hpp"), os.path.join(self._kdir, "ga_dm.hpp"), *self._kernels.values()]
        )
        defines = [("GA_N_RT_ARGS", str(G.N_RT_ARGS)), ("GA_KVER", f"0x{kver[:8]}")] + self.defines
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

    def run(self, in_bf, vl_mask, vl_out, kv_img, kv_txt, n_blocks: int = G.N_BLOCKS, dump: bool = False):
        import ttnn

        io = [*self.persistent(), in_bf, vl_mask, vl_out, kv_img, kv_txt]
        ttnn.generic_op(io, self.program(in_bf, vl_mask, vl_out, kv_img, kv_txt, n_blocks, dump))
        return vl_out, kv_img, kv_txt
