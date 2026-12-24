"""Stage 2 (``EVO_PREFIX``) host driver: shared Qwen2.5-0.5B (14L) weight arenas + per-bucket persistent program.

Optimizations:
  - Fast branchless SFPI SiLU (exp_21f + deg-5 Horner, 1.3e-5 max err) in W_PGU
  - bfp8 H_V (halves W_PGU DRAM writes & W_PDOWN DRAM reads)
  - Unfused single-op W_PDOWN (all K=152 bfp8 tiles resident in ONE MM_R op -> eliminates 14 barriers & 14 fp32 RMWs!)
  - 4-feeder KV multicast in W_PATTN (eliminates 36-46x redundant DRAM KV reads!)
  - Hoisted reconfig/init & LoFi @ONES/@IDENT across all compute loops
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .vision_program import make_constants_tensor
from .weights import Evo1FoldedWeights, pack_pair_striped_arena, row_bcast_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
EP_KERNELS = {r: str(KDIR / f"ep_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match ep_defs.hpp
CB_IN0, CB_W, CB_S16, CB_S32, CB_O16, CB_O32 = 0, 1, 2, 3, 4, 5
CB_X32, CB_SCR, CB_R, CB_Q, CB_KV, CB_MSK = 6, 7, 8, 9, 10, 11
CB_SS, CB_M, CB_PL, CB_OP, CB_PM, CB_D = 12, 13, 14, 15, 16, 17
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 18, 19, 20, 21
CB_IN08, CB_O8 = 22, 23
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096
# Worst op is unfused W_PDOWN (RPB=3, KT=152 bfp8 -> ~760 KB); 832 KB leaves >450 KB L1 headroom!
ARENA_BYTES = 851_968


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def _gu_col(p: int, t: int) -> int:
    return p + C.P_I * t  # [up(152) | gate(152)]


class EvoPrefixWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 2 across ALL prompt buckets."""

    def __init__(
        self,
        device,
        weights: Evo1FoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.max_pt = int(max_pt)
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.embed = registry.register(
            "ep/embed",
            ttnn.from_torch(
                weights.embed_tokens.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        self.wp = []
        bqkv_tiles = []
        for l, lay in enumerate(weights.prefix_layers):
            a = pack_pair_striped_arena(
                [
                    (lay.w_qkv, C.P_NQKV // 2, 7, _pair_col),
                    (lay.w_o, C.P_D, 7, None),            # ct=1: 28 cols balanced across 11 cols (3 vs 2)!
                    (lay.w_gu, C.P_I, 7, _gu_col),
                    (lay.w_down, C.P_D, 19, None),        # ct=1: 28 cols balanced across 11 cols + 2x more w_slots!
                ]
            )
            self.wp.append(registry.register(f"ep/wp_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat8_b)))
            bqkv_tiles.append(row_bcast_tiles(lay.b_qkv))

        self.bqkv = registry.register(
            "ep/bqkv",
            ttnn.from_torch(
                torch.cat(bqkv_tiles, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.norm_w = registry.register(
            "ep/norm_w",
            ttnn.from_torch(
                row_bcast_tiles(weights.lm_norm_w).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = consts if consts is not None else registry.register("ep/consts", make_constants_tensor(device))

        def scratch(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        rows = self.max_pt * TILE
        self.x_v = scratch("ep/x_v", [rows, C.P_HIDDEN], ttnn.bfloat16)  # bf16 residual (2x faster DRAM + UNPACR!)
        self.xn_v = scratch("ep/xn_v", [rows, C.P_HIDDEN], ttnn.bfloat8_b)  # bfp8 -> 2x faster UNPACR_B & DRAM!
        self.q_v = scratch("ep/q_v", [C.P_HQ * rows, 64], ttnn.bfloat16)
        self.k_v = scratch("ep/k_v", [rows, 128], ttnn.bfloat16)
        self.v_v = scratch("ep/v_v", [rows, 128], ttnn.bfloat16)
        self.ctx_v = scratch("ep/ctx_v", [rows, C.P_HIDDEN], ttnn.bfloat8_b)  # bfp8 -> 2x faster UNPACR_B & DRAM!
        self.h_v = scratch("ep/h_v", [rows, 4864], ttnn.bfloat8_b)


class EvoPrefixProgram:
    """Persistent ``EVO_PREFIX`` stage for one compiled prompt bucket."""

    def __init__(
        self,
        device,
        shared: EvoPrefixWeightsOnDevice,
        preset: C.Evo1CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.rpb = (self.pt + 7) // 8
        assert self.rpb <= 3, f"PT={self.pt} yields rpb={self.rpb} > 3 (RoPE requires rpb <= 3)"
        self.nb = (self.pt + self.rpb - 1) // self.rpb
        self.mt = self.nb * self.rpb

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> List[int]:
        wf = self._noc[(x, 8)]
        hub = self._noc[(self.ncol - 1, 9)]
        g = self._rect((0, 0), (self.ncol - 1, 9))
        return [
            x,
            y,
            y * self.ncol + x,
            wf[0],
            wf[1],
            hub[0],
            hub[1],
            self._noc[(x, 0)][0],
            self._noc[(0, 0)][0],
            self._noc[(self.ncol - 1, 0)][0],
            g[0],
            g[1],
            g[2],
            g[3],
            *[self._noc[(x, yy)][1] for yy in range(10)],
        ]

    def _common_args(self, vis_out, fused_out, src_idx, causal_mask, cos_p, sin_p) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(vis_out),
            addr(fused_out),
            addr(sh.x_v),
            addr(sh.xn_v),
            addr(sh.q_v),
            addr(sh.k_v),
            addr(sh.v_v),
            addr(sh.ctx_v),
            addr(sh.h_v),
            addr(src_idx),
            addr(sh.embed),
            addr(causal_mask),
            addr(cos_p),
            addr(sin_p),
            addr(sh.bqkv),
            addr(sh.norm_w),
            addr(sh.consts),
            *[addr(t) for t in sh.wp],
            *[self._noc[(x, 0)][0] for x in range(self.ncol)],
        ]

    def _cb_descriptors(self):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])

        def cbd(total, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=total,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
        cbs = [
            cbd(4 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(T8, CB_W, bfp8, T8),
            cbd(T8, CB_IN08, bfp8, T8),
            cbd(T8, CB_O8, bfp8, T8),
        ]
        for idx in (CB_IN0, CB_S16, CB_O16, CB_Q, CB_KV, CB_MSK, CB_SS, CB_M, CB_OP, CB_PM, CB_S32, CB_X32):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_O32, CB_SCR, CB_R, CB_PL, CB_D):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        return cbs

    def program(self, vis_out, fused_out, src_idx, causal_mask, cos_p, sin_p):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.nb,
            self.rpb,
            self.mt,
            f32_bits(C.P_RMS_EPS),
            f32_bits(1.0 / float(C.P_HIDDEN)),
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.shared.x_v).get_compile_time_args(),
        ]
        common = self._common_args(vis_out, fused_out, src_idx, causal_mask, cos_p, sin_p)
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_empty[x][y] = []

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_PL,):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("EVO_NCOL", str(self.ncol)),
            ("EVO_MM_FID", str(self.preset.mm_fidelity)),
            ("EVO_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=EP_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=EP_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=EP_KERNELS["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_empty,
                common_runtime_args=[],
                defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._cb_descriptors())

    def io_tensors(self, vis_out, fused_out, src_idx, causal_mask, cos_p, sin_p) -> List:
        sh = self.shared
        return [
            vis_out,
            fused_out,
            src_idx,
            causal_mask,
            cos_p,
            sin_p,
            sh.x_v,
            sh.xn_v,
            sh.q_v,
            sh.k_v,
            sh.v_v,
            sh.ctx_v,
            sh.h_v,
            sh.embed,
            sh.bqkv,
            sh.norm_w,
            sh.consts,
            *sh.wp,
        ]

    def run(self, vis_out, fused_out, src_idx, causal_mask, cos_p, sin_p) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(vis_out, fused_out, src_idx, causal_mask, cos_p, sin_p),
            self.program(vis_out, fused_out, src_idx, causal_mask, cos_p, sin_p),
        )
