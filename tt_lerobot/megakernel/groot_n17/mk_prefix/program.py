# SPDX-License-Identifier: Apache-2.0
"""Stage 2A (GR00T_PREFIX) persistent ``ttnn.generic_op`` megakernel launcher (8-bank bfp8)."""

from __future__ import annotations

import os
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import kernel_source_digest, upload_bank_striped_arena

from ..config import GR00TN17LayoutSpec, LAYOUT_DROID
from ..preprocess import build_image_local_placement
from . import arena as A
from . import geometry as G

KERNELS = {r: os.path.join(G.KDIR, f"gp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}
SLOTS_DEFAULT = 44


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class PrefixMK:
    def __init__(
        self,
        device,
        layers: Sequence[Dict[str, torch.Tensor]],
        *,
        layout_spec: GR00TN17LayoutSpec = LAYOUT_DROID,
        slots: int = SLOTS_DEFAULT,
        eps: float = 1e-6,
        fidelity: str = "HiFi2",
        mlp_fidelity: str = "LoFi",
        defines: Sequence[Tuple[str, str]] = (),
        timings: Optional[Dict[str, float]] = None,
    ):
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        g = device.compute_with_storage_grid_size()
        self.grid = (int(g.x), int(g.y))
        self.geo = G.build(*self.grid)
        self.slots = int(slots)
        if G.cb_bytes(self.slots) > G.CB_LIMIT:
            raise ValueError(f"GR00T_PREFIX CBs {G.cb_bytes(self.slots)} B > {G.CB_LIMIT} (slots={self.slots})")
        if len(layers) != G.N_LAYERS:
            raise ValueError(f"Expected {G.N_LAYERS} LLM layers, got {len(layers)}")
        self.fidelity = str(fidelity)
        self.mlp_fidelity = str(mlp_fidelity)
        fid_map = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
        self.defines = list(defines) + [
            ("GP_FID", str(fid_map[self.fidelity])),
            ("GP_MLP_FID", str(fid_map[self.mlp_fidelity])),
        ]
        self.eps = float(eps)

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.grid[0]):
            for y in range(self.grid[1]):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

        dram = ttnn.DRAM_MEMORY_CONFIG
        self.arenas = [upload_bank_striped_arena(device, A.layer_arena(lw, self.geo), dtype=ttnn.bfloat8_b) for lw in layers]
        t1 = time.perf_counter()
        up_tiles = lambda t, dt: ttnn.from_torch(
            A.untilize(t).reshape(1, 1, -1, 32), dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        )
        self.gam = ttnn.from_torch(
            A.gamma_table(layers, self.geo).reshape(1, 1, -1, 32),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        self.consts = up_tiles(A.const_tiles().float(), ttnn.bfloat16)

        self.t0_list, p_local = build_image_local_placement(layout_spec)
        self.place = ttnn.from_torch(
            p_local.reshape(1, 1, G.MT * 32, 64).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        causal = torch.tril(torch.ones(G.MT * 32, G.MT * 32, dtype=torch.bool))
        mask_t = torch.zeros(G.MT * 32, G.MT * 32, dtype=torch.float32)
        mask_t.masked_fill_(~causal, -1e9)
        self.mask = ttnn.from_torch(
            mask_t.reshape(1, 1, G.MT * 32, G.MT * 32).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        )
        stage_m = G.MT | 1
        self.stage = ttnn.from_torch(
            torch.zeros(1, 1, 2 * G.NHH * stage_m, G.STAGE_PAGE // 2, dtype=torch.bfloat16),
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
        self.arena_bytes = G.N_LAYERS * self.geo.layer_pages_total() * G.PAGE_TILES * G.T8
        if timings is not None:
            timings["mk_prefix_pack_upload_s"] = t1 - t0
            timings["mk_prefix_init_s"] = time.perf_counter() - t0
        self._desc: Dict[Tuple, object] = {}

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def persistent(self) -> List:
        return [*self.arenas, self.gam, self.consts, self.place, self.mask, self.stage, self.xdump]

    def common_args(self, text, rope, img, deep, out_bf, n_layers: int = G.N_LAYERS, dump: bool = False) -> List[int]:
        g = self.geo
        c = [0] * G.N_COMMON_ARGS
        c[G.C_ALL_X0 : G.C_ALL_Y1 + 1] = G.rect_of(g, self.noc)
        c[G.C_N_ALL] = g.n
        c[G.C_HUB_X], c[G.C_HUB_Y] = self.noc(g.core(g.hub_idx))
        c[G.C_NL] = int(n_layers)
        c[G.C_DUMP] = int(bool(dump))
        c[G.C_EPS] = f32_bits(self.eps)
        c[G.C_INV_HD] = f32_bits(1.0 / 128.0)
        c[G.C_NBAND] = g.n_band
        c[G.C_STAGE] = self.stage.buffer_address()
        c[G.C_TEXT] = text.buffer_address()
        c[G.C_IMG] = img.buffer_address()
        for i in range(3):
            c[G.C_DEEP0 + i] = deep[i].buffer_address()
        c[G.C_PLACE] = self.place.buffer_address()
        c[G.C_MASK] = self.mask.buffer_address()
        c[G.C_ROPE] = rope.buffer_address()
        c[G.C_GAM] = self.gam.buffer_address()
        c[G.C_CONST] = self.consts.buffer_address()
        c[G.C_OUT_BF] = out_bf.buffer_address()
        c[G.C_XDUMP] = self.xdump.buffer_address()
        for i, a in enumerate(self.arenas):
            c[G.C_ARENA0 + i] = a.buffer_address()
        return c

    def program(self, text, rope, img, deep, out_bf, n_layers: int = G.N_LAYERS, dump: bool = False):
        import ttnn

        common = self.common_args(text, rope, img, deep, out_bf, n_layers, dump)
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
        args = G.core_args(g, self.noc, self.t0_list)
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
            [os.path.join(G.KDIR, "gp_defs.hpp"), os.path.join(G.KDIR, "gp_dm.hpp"), *KERNELS.values()]
        )
        defines = [("GP_N_RT_ARGS", str(G.N_RT_ARGS)), ("GP_KVER", f"0x{kver[:8]}")] + self.defines
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNELS["trisc"],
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

    def run(self, text, rope, img, deep, out_bf, n_layers: int = G.N_LAYERS, dump: bool = False):
        import ttnn

        io = [*self.persistent(), text, rope, img, *deep, out_bf]
        ttnn.generic_op(io, self.program(text, rope, img, deep, out_bf, n_layers, dump))
        return out_bf
