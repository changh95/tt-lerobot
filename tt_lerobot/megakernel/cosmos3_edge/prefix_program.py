"""Stage 1 (``C3E_PREFIX``) v2 host driver: 50/50 West/East bank-local 100% L1-resident 28L Nemotron-3 Prefix."""

from __future__ import annotations

import os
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
from .weights import (
    Cosmos3EdgeFoldedWeights,
    build_qkv_we_order,
    discover_dram_halves,
    make_base_constants_tensor,
    pack_we_banklocal_8bank_arena,
    permute_qkv_we,
)

KDIR = Path(__file__).resolve().parent / "kernels"
CP_KERNELS = {r: str(KDIR / f"cp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match cp_defs.hpp (0..26)
CB_IN0, CB_IN08, CB_W8, CB_S16, CB_S32, CB_O8, CB_O16 = 0, 1, 2, 3, 4, 5, 6
CB_STAT, CB_R, CB_D, CB_KSCR, CB_QKV_Q, CB_Q, CB_KV8 = 7, 8, 9, 10, 11, 12, 13
CB_SS, CB_P, CB_M, CB_OP, CB_SCR, CB_ARENA = 14, 15, 16, 17, 18, 19
CB_CONST, CB_SYNC, CB_ROPE, CB_KNORM, CB_MASKL1, CB_XRES_A, CB_XRES_B = 20, 21, 22, 23, 24, 25, 26

ARENA_BYTES = 10 * 69_632  # 696,320 B (exact multiple of T8, T16, T32)
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096


def _pack_compact_knorm(prefix_layers) -> torch.Tensor:
    """Pack all 28 layers' ``k_norm_und_for_gen_w`` (128 floats) into 4 compact bf16 tiles ``[4*32, 32]``."""
    t = torch.zeros(C.HD_T, TILE, TILE, dtype=torch.bfloat16)
    for l, lay in enumerate(prefix_layers):
        v = lay.k_norm_und_for_gen_w.to(torch.bfloat16).reshape(C.HD_T, TILE)
        for d in range(C.HD_T):
            t[d, l, :] = v[d]
    return t.reshape(C.HD_T * TILE, TILE).contiguous()


class C3EPrefixWeightsOnDevice:
    """Shared device weight arenas & bfp8 K_ALL/V_ALL caches for Stage 1 across ALL prompt buckets."""

    def __init__(
        self,
        device,
        weights: Cosmos3EdgeFoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
        ncol: int = 11,
    ) -> None:
        import ttnn

        self.device = device
        self.max_pt = int(max_pt)
        self.ncol = int(ncol)
        self.east_x, self.west_banks, self.east_banks = discover_dram_halves(device, ncol=self.ncol)
        _, self.qkv_packed = build_qkv_we_order(ncol=self.ncol, east_x=self.east_x)
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.embed = registry.register(
            "cp/embed",
            ttnn.from_torch(
                weights.embed_tokens.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # 28 bfp8 proportional West/East bank-local 8-bank arenas (~414 GB/s sustained, np_max=3 on QKV/O/DOWN, 7 on UP!):
        #   QKV:  ct=4, pc=16, ng=32 (WE balanced head order) -> 17 slots/bank
        #   O:    ct=2, pc=16, ng=32                          -> 17 slots/bank
        #   UP:   ct=4, pc=16, ng=72                          -> 39 slots/bank
        #   DOWN: ct=2, pc=24, ng=32                          -> 51 slots/bank
        self.wu: List[Any] = []
        for l, lay in enumerate(weights.prefix_layers):
            w_qkv_bal = permute_qkv_we(lay.w_qkv, ncol=self.ncol, east_x=self.east_x)
            ops: List[Tuple[torch.Tensor, int, int, int]] = [(w_qkv_bal, 32, 16, 4)]
            if l < C.NUM_LAYERS - 1:
                assert lay.w_o is not None and lay.w_up is not None and lay.w_down is not None
                ops.extend(
                    [
                        (lay.w_o, 32, 16, 2),
                        (lay.w_up, 72, 16, 4),
                        (lay.w_down, 32, 24, 2),
                    ]
                )
            arena = pack_we_banklocal_8bank_arena(
                ops,
                ncol=self.ncol,
                east_x=self.east_x,
                west_banks=self.west_banks,
                east_banks=self.east_banks,
            )
            self.wu.append(
                registry.register(f"cp/wu_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
            )

        self.knorm = registry.register(
            "cp/knorm",
            ttnn.from_torch(
                _pack_compact_knorm(weights.prefix_layers),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = (
            consts if consts is not None else registry.register("cp/consts", make_base_constants_tensor(device))
        )

        # Consolidated 28-layer bfp8 K_und_for_gen ([layer, g, d, t]) & V_und ([layer, g, t, d]) caches for Stage 2!
        rows = self.max_pt * TILE
        self.k_all = registry.register(
            "cp/k_all",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.NUM_LAYERS * rows, C.NKV_T * TILE]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.v_all = registry.register(
            "cp/v_all",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.NUM_LAYERS * rows, C.NKV_T * TILE]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, dram
            ),
        )


class C3EPrefixProgram:
    """Persistent ``C3E_PREFIX`` v2 stage for one compiled prompt bucket."""

    def __init__(
        self,
        device,
        shared: C3EPrefixWeightsOnDevice,
        preset: C.Cosmos3EdgeCompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.p_tok = preset.prompt_bucket

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> List[int]:
        wf = self._noc[(x, 9)]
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
            self.shared.qkv_packed[x],
        ]

    def _common_args(self, tokens, mask_2d, cos_p, sin_p) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.k_all),
            addr(sh.v_all),
            addr(tokens),
            addr(sh.embed),
            addr(mask_2d),
            addr(cos_p),
            addr(sin_p),
            addr(sh.knorm),
            addr(sh.consts),
            *[addr(t) for t in sh.wu],
            *[self._noc[(x, 0)][0] for x in range(self.ncol)],
        ]

    def _cb_descriptors(self):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32

        arena_fds = [
            ttnn.CBFormatDescriptor(buffer_index=CB_IN0, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_IN08, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_W8, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_S16, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_S32, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_O8, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_O16, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_STAT, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_R, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_D, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_KSCR, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_QKV_Q, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_KV8, data_format=bfp8, page_size=T8),
            ttnn.CBFormatDescriptor(buffer_index=CB_SS, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_P, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_OP, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SCR, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=bf16, page_size=ARENA_BYTES),
        ]

        def cbd(total, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=total,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        return [
            ttnn.CBDescriptor(total_size=ARENA_BYTES, core_ranges=cores, format_descriptors=arena_fds),
            cbd(3 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(8 * T16, CB_ROPE, bf16, T16),
            cbd(4 * T16, CB_KNORM, bf16, T16),
            cbd(self.pt * T16, CB_MASKL1, bf16, T16),
            cbd(8 * T32, CB_XRES_A, fp32, T32),
            cbd(8 * T32, CB_XRES_B, fp32, T32),
        ]

    def program(self, tokens, mask_2d, cos_p, sin_p):
        import ttnn

        sh = self.shared
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            sh.max_pt,
            self.p_tok,
            f32_bits(C.RMS_EPS),
            f32_bits(1.0 / float(C.HIDDEN_SIZE)),
            f32_bits(1.0 / float(C.HEAD_DIM)),
            sh.east_x,
            *sh.west_banks,
            *sh.east_banks,
            *ttnn.TensorAccessorArgs(sh.k_all).get_compile_time_args(),
        ]
        common = self._common_args(tokens, mask_2d, cos_p, sin_p)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [x, y, sh.qkv_packed[x]]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_KSCR, CB_XRES_A, CB_XRES_B):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        lin_fid = int(os.environ.get("C3E_LIN_FID", str(self.preset.mm_fidelity)))
        defines = [
            ("C3E_NCOL", str(self.ncol)),
            ("C3E_MM_FID", str(self.preset.mm_fidelity)),
            ("C3E_LIN_FID", str(lin_fid)),
            ("C3E_ATT_FID", str(self.preset.att_fidelity)),
        ]
        if os.environ.get("C3E_NO_DRAM", "0") == "1":
            defines.append(("C3E_NO_DRAM", "1"))
        if os.environ.get("C3E_NO_MATH", "0") == "1":
            defines.append(("C3E_NO_MATH", "1"))

        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=CP_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=CP_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=CP_KERNELS["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_t,
                common_runtime_args=[],
                defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._cb_descriptors())

    def io_tensors(self, tokens, mask_2d, cos_p, sin_p) -> List:
        sh = self.shared
        return [
            tokens,
            mask_2d,
            cos_p,
            sin_p,
            sh.k_all,
            sh.v_all,
            sh.embed,
            sh.knorm,
            sh.consts,
            *sh.wu,
        ]

    def run(self, tokens, mask_2d, cos_p, sin_p) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(tokens, mask_2d, cos_p, sin_p),
            self.program(tokens, mask_2d, cos_p, sin_p),
        )
