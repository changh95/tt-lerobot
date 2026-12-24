# SPDX-License-Identifier: Apache-2.0
"""LaWAM PREFIX persistent ``ttnn.generic_op`` megakernel: Qwen3-VL-2B 16L LM + final RMSNorm -> ``h_vlm``."""

from __future__ import annotations

import os
import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import upload_bank_striped_arena

from ..preprocess import llm_1d_rope_table, llm_causal_mask
from . import arena as A
from . import geometry as G

KERNELS = {r: os.path.join(G.KDIR, f"mp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

OPTS = {
    "qkvb": {"defines": [("MP_QKVB", "1")], "geo": {"qkvb": True}},
    "gupk": {"defines": [("MP_GUPK", "1")], "geo": {"gupk": True}},
    "deep": {"defines": [("MP_SLIM", "1")], "geo": {}, "slim": True, "slots": 54},
    "kvg": {"defines": [("MP_KVG", "1")], "geo": {"kvg": True}},
}
DEFAULT_OPT = "qkvb+gupk+deep+kvg"


def opt_options(opt: Optional[str] = None) -> Dict:
    opt = DEFAULT_OPT if opt is None else opt
    opt = "" if opt.strip() in ("", "none") else opt
    out = {"defines": [], "geo": {}, "opt": opt, "slim": False, "slots": 12}
    for p in [x for x in opt.replace(",", "+").split("+") if x]:
        if p not in OPTS:
            raise ValueError(f"PREFIX option {p!r} not in {sorted(OPTS)}")
        out["defines"] += OPTS[p]["defines"]
        out["geo"].update(OPTS[p]["geo"])
        out["slim"] = out["slim"] or OPTS[p].get("slim", False)
        out["slots"] = max(out["slots"], OPTS[p].get("slots", 12))
    return out


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class PrefixMK:
    def __init__(
        self,
        device,
        layers: Sequence[Dict[str, torch.Tensor]],
        final_norm: torch.Tensor,
        buckets: Sequence[int] = (224, 256, 288, 320),
        *,
        slots: Optional[int] = None,
        eps: float = 1e-6,
        opt: Optional[str] = None,
        fidelity: str = "HiFi2",
        timings: Optional[Dict[str, float]] = None,
    ):
        import ttnn

        t0 = time.perf_counter()
        self.device = device
        g = device.compute_with_storage_grid_size()
        self.grid = (int(g.x), int(g.y))
        self.buckets = tuple(sorted(int(b) for b in buckets))
        oo = opt_options(opt)
        self.opt = oo["opt"]
        self.slim = oo["slim"]
        self.slots = oo["slots"] if slots is None else int(slots)
        self.fidelity = str(fidelity)
        fid_map = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
        if G.cb_bytes(self.slots, self.slim) > G.CB_LIMIT:
            raise ValueError(f"PREFIX CBs {G.cb_bytes(self.slots, self.slim)} > {G.CB_LIMIT}")
        self.geo = {b: G.build(self.grid[0], self.grid[1], b // 32, **oo["geo"]) for b in self.buckets}
        self.defines = list(oo["defines"]) + [("MP_FID", str(fid_map[self.fidelity]))]
        self.eps = eps
        if len(layers) != G.N_LAYERS:
            raise ValueError(f"Expected {G.N_LAYERS} LLM layers, got {len(layers)}")

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.grid[0]):
            for y in range(self.grid[1]):
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(c.x), int(c.y))

        g0 = self.geo[self.buckets[0]]
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.arenas = [upload_bank_striped_arena(device, A.layer_arena(lw, g0), dtype=ttnn.bfloat8_b) for lw in layers]
        t1 = time.perf_counter()
        up_tiles = lambda t, dt: ttnn.from_torch(
            A.untilize(t).reshape(1, 1, -1, 32), dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        )
        self.gam = up_tiles(A.gamma_table(layers, final_norm), ttnn.float32)
        self.consts = up_tiles(A.const_tiles().float(), ttnn.bfloat16)

        # Static per-bucket 1D sequential RoPE table & right-padded causal mask (constant for all instructions!)
        self.rope = {
            b: ttnn.from_torch(
                llm_1d_rope_table(b).reshape(1, 1, b, 256), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
            )
            for b in self.buckets
        }
        self.mask = {
            b: ttnn.from_torch(
                llm_causal_mask(b).reshape(1, 1, b, b), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
            )
            for b in self.buckets
        }

        mmax = max((b // 32) | 1 for b in self.buckets)
        self.stage = ttnn.from_torch(
            torch.zeros(1, 1, 2 * G.NHH * mmax, G.STAGE_PAGE // 2, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram,
        )
        self.xdump = ttnn.from_torch(
            torch.zeros(1, 1, max(self.buckets), 2048), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        )
        n = self.grid[0] * self.grid[1]
        self.prof = ttnn.from_torch(
            torch.zeros(1, 1, n, G.PROF_WORDS, dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram,
        )
        self._desc: Dict[Tuple, object] = {}
        if timings is not None:
            timings["mk_prefix_pack_upload_s"] = t1 - t0
            timings["mk_prefix_consts_s"] = time.perf_counter() - t1

    def noc(self, xy) -> Tuple[int, int]:
        return self._noc[tuple(xy)]

    def persistent(self) -> List:
        return [*self.arenas, self.gam, self.consts, *self.rope.values(), *self.mask.values(), self.stage, self.xdump, self.prof]

    def common_args(self, bucket: int, text, img, deep, place, hvlm, n_layers: int = G.N_LAYERS, dump: bool = False) -> List[int]:
        g = self.geo[bucket]
        c = [0] * G.N_COMMON_ARGS
        c[G.C_ALL_X0:G.C_ALL_Y1 + 1] = G.rect_of(g, self.noc)
        c[G.C_N_ALL] = g.n
        c[G.C_HUB_X], c[G.C_HUB_Y] = self.noc(g.core(g.hub_idx))
        c[G.C_NL] = int(n_layers)
        c[G.C_DUMP] = int(bool(dump))
        c[G.C_EPS] = f32_bits(self.eps)
        c[G.C_INV_D] = f32_bits(1.0 / 2048.0)
        c[G.C_INV_HD] = f32_bits(1.0 / 128.0)
        c[G.C_STAGE] = self.stage.buffer_address()
        c[G.C_TEXT] = text.buffer_address()
        c[G.C_IMG] = img.buffer_address()
        for i in range(3):
            c[G.C_DEEP0 + i] = deep[i].buffer_address()
        c[G.C_PLACE] = place.buffer_address()
        c[G.C_MASK] = self.mask[bucket].buffer_address()
        c[G.C_ROPE] = self.rope[bucket].buffer_address()
        c[G.C_GAM] = self.gam.buffer_address()
        c[G.C_CONST] = self.consts.buffer_address()
        c[G.C_HVLM] = hvlm.buffer_address()
        c[G.C_XDUMP] = self.xdump.buffer_address()
        c[G.C_PROF] = self.prof.buffer_address()
        c[G.C_NBAND] = g.n_band
        for i, a in enumerate(self.arenas):
            c[G.C_ARENA0 + i] = a.buffer_address()
        for gi, (x0, y0, x1, y1) in enumerate(g.rects):
            c[G.C_RECT0 + 5 * gi], c[G.C_RECT0 + 5 * gi + 1] = self.noc((x0, y0))
            c[G.C_RECT0 + 5 * gi + 2], c[G.C_RECT0 + 5 * gi + 3] = self.noc((x1, y1))
            c[G.C_RECT0 + 5 * gi + 4] = len(g.rect_cores(gi))
        return c

    def program(self, bucket: int, text, img, deep, place, hvlm, n_layers: int = G.N_LAYERS, dump: bool = False):
        import ttnn

        common = self.common_args(bucket, text, img, deep, place, hvlm, n_layers, dump)
        key = (bucket, tuple(common))
        if key in self._desc:
            return self._desc[key]
        g = self.geo[bucket]
        gx, gy = self.grid
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        fmt = {"bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16, "fp32": ttnn.float32, "raw": ttnn.bfloat16}
        cbs = []
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cb in G.cb_table(self.slots, self.slim):
            fds = []
            for cb_id, f, page, unpack32 in cb.cb_ids:
                fds.append(ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=fmt[f],
                                                   page_size=page if f != "raw" else cb.total_bytes))
                if unpack32:
                    modes[cb_id] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cbs.append(ttnn.CBDescriptor(total_size=cb.total_bytes, core_ranges=cores, format_descriptors=fds))
        ct = [g.m, gx, self.slots]
        assert len(ct) == G.CT_ACC0
        ct += list(ttnn.TensorAccessorArgs(self.stage).get_compile_time_args())
        args = G.core_args(g, self.noc)
        rt = ttnn.RuntimeArgs()
        for x in range(gx):
            for y in range(gy):
                rt[x][y] = args[(x, y)]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, self.fidelity), fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
        )
        cc.unpack_to_dest_mode = modes
        defines = [("MP_N_RT_ARGS", str(G.N_RT_ARGS)), ("MP_BUCKET", str(bucket))] + self.defines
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

    def run(self, bucket: int, text, img, deep, place, hvlm, n_layers: int = G.N_LAYERS, dump: bool = False):
        import ttnn

        io = [*self.arenas, self.gam, self.consts, self.rope[bucket], self.mask[bucket], self.stage,
              text, img, *deep, place, self.xdump, self.prof, hvlm]
        ttnn.generic_op(io, self.program(bucket, text, img, deep, place, hvlm, n_layers, dump))
        return hvlm
