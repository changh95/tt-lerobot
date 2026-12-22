"""Stage 1 (``C3E_PREFIX``) host driver: 28L Nemotron-3 Dense VL Understanding Pathway -> K_und_for_gen & V_und."""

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
from .weights import (
    Cosmos3EdgeFoldedWeights,
    make_base_constants_tensor,
    pack_pair_striped_arena,
    row_bcast_tiles,
)

KDIR = Path(__file__).resolve().parent / "kernels"
CP_KERNELS = {r: str(KDIR / f"cp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match cp_defs.hpp
CB_IN0, CB_W8, CB_S16, CB_S32, CB_O16, CB_O32 = 0, 1, 2, 3, 4, 5
CB_X32, CB_SCR, CB_R, CB_Q, CB_KV, CB_MSK = 6, 7, 8, 9, 10, 11
CB_SS, CB_M, CB_PL, CB_OP, CB_D = 12, 13, 14, 15, 16
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA, CB_STAT = 17, 18, 19, 20, 21
OPD_BYTES = 256
SYNC_BYTES = 80 * 16
T8, T16, T32 = 1088, 2048, 4096


class C3EPrefixWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 1 across ALL prompt buckets."""

    def __init__(
        self,
        device,
        weights: Cosmos3EdgeFoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.max_pt = int(max_pt)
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

        # 28 bfp8 8-bank striped arenas: layers 0..26 hold [QKV, O, UP, DOWN]; layer 27 holds [QKV]
        self.wu: List[Any] = []
        knorm_tiles: List[torch.Tensor] = []
        for l, lay in enumerate(weights.prefix_layers):
            ops = [(lay.w_qkv, C.NQKV_T // 2, 16, 2)]
            if l < C.NUM_LAYERS - 1:
                assert lay.w_o is not None and lay.w_up is not None and lay.w_down is not None
                ops.extend(
                    [
                        (lay.w_o, C.D_T // 2, 16, 2),
                        (lay.w_up, C.I_T // 2, 16, 2),
                        (lay.w_down, C.D_T // 2, 32, 2),
                    ]
                )
            arena = pack_pair_striped_arena(ops)
            self.wu.append(
                registry.register(f"cp/wu_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
            )
            knorm_tiles.append(row_bcast_tiles(lay.k_norm_und_for_gen_w))

        self.knorm = registry.register(
            "cp/knorm",
            ttnn.from_torch(
                torch.cat(knorm_tiles, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = (
            consts if consts is not None else registry.register("cp/consts", make_base_constants_tensor(device))
        )

        def scratch(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        rows = self.max_pt * TILE
        self.x_u = scratch("cp/x_u", [rows, C.HIDDEN_SIZE], ttnn.float32)
        self.xn_u = scratch("cp/xn_u", [rows, C.HIDDEN_SIZE], ttnn.bfloat16)
        self.q_u = scratch("cp/q_u", [C.NUM_Q_HEADS * rows, C.HEAD_DIM], ttnn.bfloat16)
        self.k_raw = scratch("cp/k_raw", [rows, C.NKV_T * TILE], ttnn.bfloat16)
        self.k_self = scratch("cp/k_self", [rows, C.NKV_T * TILE], ttnn.bfloat16)
        self.ctx_u = scratch("cp/ctx_u", [rows, C.HIDDEN_SIZE], ttnn.bfloat16)
        self.h_u = scratch("cp/h_u", [rows, C.INTERMEDIATE_SIZE], ttnn.bfloat16)

        # Consolidated 28-layer K_und_for_gen / V_und caches shared with Stage 2 (C3E_GEN_DENOISE)!
        self.k_all = scratch("cp/k_all", [C.NUM_LAYERS * rows, C.NKV_T * TILE], ttnn.bfloat16)
        self.v_all = scratch("cp/v_all", [C.NUM_LAYERS * rows, C.NKV_T * TILE], ttnn.bfloat16)


class C3EPrefixProgram:
    """Persistent ``C3E_PREFIX`` stage for one compiled prompt bucket."""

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
        # Worst L1 op: W_DOWN (576 KB in0 + 204 KB w + 32 KB s32 + 16 KB o32 = 828 KB)
        self.arena_bytes = 917_504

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
        ]

    def _common_args(self, tokens, mask_2d, cos_p, sin_p) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.x_u),
            addr(sh.xn_u),
            addr(sh.q_u),
            addr(sh.k_raw),
            addr(sh.k_self),
            addr(sh.ctx_u),
            addr(sh.h_u),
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

        def cbd(total, idx, fmt, page):
            return ttnn.CBDescriptor(
                total_size=total,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
            )

        bf16, bfp8, fp32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
        cbs = [
            cbd(3 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(T8, CB_W8, bfp8, T8),
        ]
        for idx in (CB_IN0, CB_S16, CB_O16, CB_Q, CB_KV, CB_MSK, CB_SS, CB_M, CB_OP):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_O32, CB_X32, CB_SCR, CB_R, CB_PL, CB_D, CB_STAT):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(self.arena_bytes, CB_ARENA, bf16, self.arena_bytes))
        return cbs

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
            *ttnn.TensorAccessorArgs(self.shared.x_u).get_compile_time_args(),
        ]
        common = self._common_args(tokens, mask_2d, cos_p, sin_p)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [y * self.ncol + x]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_PL):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("C3E_NCOL", str(self.ncol)),
            ("C3E_MM_FID", str(self.preset.mm_fidelity)),
            ("C3E_ATT_FID", str(self.preset.att_fidelity)),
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
            sh.x_u,
            sh.xn_u,
            sh.q_u,
            sh.k_raw,
            sh.k_self,
            sh.ctx_u,
            sh.h_u,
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
