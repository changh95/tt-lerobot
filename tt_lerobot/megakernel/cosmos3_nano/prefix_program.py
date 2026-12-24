"""Stage 1 (``C3N_PREFIX``) v2 host driver: 50/50 West/East bank-local DRAM + L1-resident Dual-NoC rings."""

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
    Cosmos3NanoWeightsHandle,
    build_qkv_we_order,
    discover_dram_halves,
    make_base_constants_tensor,
    pack_we_banklocal_8bank_arena,
    permute_qkv_balanced_quads,
    row_bcast_tiles,
)

KDIR = Path(__file__).resolve().parent / "kernels"
CP_KERNELS = {r: str(KDIR / f"cp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match cp_defs.hpp (0..24 < 32)
CB_IN0, CB_IN08, CB_W8, CB_S16, CB_S32, CB_O8, CB_O16 = 0, 1, 2, 3, 4, 5, 6
CB_SCR, CB_R, CB_D, CB_STAT, CB_Q, CB_KV, CB_SS, CB_P, CB_M, CB_OP, CB_ARENA = (
    7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17
)
CB_CONST, CB_SYNC, CB_OPD, CB_ROPE, CB_MASK_P, CB_XRES_A, CB_XRES_B = 18, 19, 20, 21, 22, 23, 24

ARENA_BYTES = 16 * 69_632  # 1,114,112 B
OPD_BYTES = 256
SYNC_BYTES = 128 * 16
T8, T16, T32 = 1088, 2048, 4096


class C3NPrefixWeightsOnDevice:
    """Shared device weight arenas (50/50 West/East bank-local) & K_ALL/V_ALL caches for Stage 1."""

    def __init__(
        self,
        device,
        weights: Cosmos3NanoWeightsHandle,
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

        emb_bf16 = weights.load_embed_tokens_bf16()
        self.embed = registry.register(
            "cp/embed",
            ttnn.from_torch(
                emb_bf16,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        del emb_bf16

        # Stream 36 bfp8 8-bank West/East bank-local arenas (L0..34: [QKV, O, GU, DOWN]; L35: [QKV])
        self.wu: List[Any] = []
        pvec_tiles: List[torch.Tensor] = []
        for l, lay in weights.iter_prefix_layers():
            w_qkv_bal = permute_qkv_balanced_quads(lay.w_qkv, ncol=self.ncol, east_x=self.east_x)
            ops = [(w_qkv_bal, 48, 16, 4)]
            if l < C.NUM_LAYERS - 1:
                assert lay.w_o is not None and lay.w_gu is not None and lay.w_down is not None
                ops.extend(
                    [
                        (lay.w_o, C.D_T // 2, 32, 2),
                        (lay.w_gu, C.I_T // 4, 8, 8),
                        (lay.w_down, C.D_T // 2, 32, 2),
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
            pvec_tiles.append(torch.cat([row_bcast_tiles(lay.q_norm_w_scaled), row_bcast_tiles(lay.k_norm_w)], dim=0))
            del arena, ops, w_qkv_bal, lay

        self.pvec = registry.register(
            "cp/pvec",
            ttnn.from_torch(
                torch.cat(pvec_tiles, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = (
            consts if consts is not None else registry.register("cp/consts", make_base_constants_tensor(device))
        )

        # Consolidated 36-layer K / V caches shared with Stage 2 (ZERO intermediate DRAM scratch!)
        rows = self.max_pt * TILE
        self.k_all = registry.register(
            "cp/k_all",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.NUM_LAYERS * rows, C.NKV_T * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.v_all = registry.register(
            "cp/v_all",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.NUM_LAYERS * rows, C.NKV_T * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )


class C3NPrefixProgram:
    """Persistent ``C3N_PREFIX`` v2 stage for one compiled prompt bucket."""

    def __init__(
        self,
        device,
        shared: C3NPrefixWeightsOnDevice,
        preset: C.Cosmos3NanoCompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.p_tok = preset.prompt_bucket
        self.arena_bytes = ARENA_BYTES
        self.east_x = shared.east_x
        self.west_banks = shared.west_banks
        self.east_banks = shared.east_banks
        self.qkv_packed = shared.qkv_packed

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
            self.qkv_packed[x],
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
            addr(sh.pvec),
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
            ttnn.CBFormatDescriptor(buffer_index=CB_SCR, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_R, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_D, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_STAT, data_format=fp32, page_size=T32),
            ttnn.CBFormatDescriptor(buffer_index=CB_Q, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_KV, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_SS, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_P, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_M, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_OP, data_format=bf16, page_size=T16),
            ttnn.CBFormatDescriptor(buffer_index=CB_ARENA, data_format=bf16, page_size=self.arena_bytes),
        ]

        def cbd(total, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=total,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        return [
            ttnn.CBDescriptor(total_size=self.arena_bytes, core_ranges=cores, format_descriptors=arena_fds),
            cbd(3 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(2 * C.HD_T * T16, CB_ROPE, bf16, T16),
            cbd(self.pt * T16, CB_MASK_P, bf16, T16),
            cbd(16 * T32, CB_XRES_A, fp32, T32),
            cbd(16 * T32, CB_XRES_B, fp32, T32),
        ]

    def program(self, tokens, mask_2d, cos_p, sin_p):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.shared.max_pt,
            self.p_tok,
            f32_bits(C.RMS_EPS),
            f32_bits(1.0 / float(C.HIDDEN_SIZE)),
            f32_bits(1.0 / float(C.HEAD_DIM)),
            self.arena_bytes,
            int(self.east_x),
            *[int(b) for b in self.west_banks],
            *[int(b) for b in self.east_banks],
            *ttnn.TensorAccessorArgs(self.shared.k_all).get_compile_time_args(),
        ]
        common = self._common_args(tokens, mask_2d, cos_p, sin_p)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [x, y, self.qkv_packed[x]]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_XRES_A, CB_XRES_B):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("C3N_NCOL", str(self.ncol)),
            ("C3N_MM_FID", str(self.preset.mm_fidelity)),
            ("C3N_ATT_FID", str(self.preset.att_fidelity)),
            ("C3N_PRE_LOFI", os.environ.get("C3N_PRE_LOFI", "1")),
        ]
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
            sh.pvec,
            sh.consts,
            *sh.wu,
        ]

    def run(self, tokens, mask_2d, cos_p, sin_p) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(tokens, mask_2d, cos_p, sin_p),
            self.program(tokens, mask_2d, cos_p, sin_p),
        )
