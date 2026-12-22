"""Stage 1 (``SMOL_VISION``) host driver: weight arenas, DRAM scratch, & persistent ``ttnn.generic_op``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .weights import SmolVLAFoldedWeights, pack_pair_striped_arena, row_bcast_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
SV_KERNELS = {r: str(KDIR / f"sv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match sv_defs.hpp
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_PART = 0, 1, 2, 3, 4, 5
CB_O16, CB_O32, CB_X32, CB_SCR, CB_R = 6, 7, 8, 9, 10
CB_Q, CB_KV, CB_SS, CB_M, CB_OP, CB_PM, CB_PL, CB_D = 11, 12, 13, 14, 15, 16, 17, 18
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 19, 20, 21, 22
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096
# Exact arena size needed (worst op is W_SFC2 with bfp8: 786432 + 208896 + 32768 + 65536 + 65536 = 1,159,168 B)
ARENA_BYTES = 1_179_648  # ~1.125 MB, leaves >150 KB L1 headroom


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def make_constants_tensor(device) -> Any:
    import ttnn

    t = torch.cat([torch.ones(TILE, TILE), torch.eye(TILE), torch.zeros(TILE, TILE)], dim=1).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 3 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class SmolVisionProgram:
    """Persistent ``SMOL_VISION`` stage (12L SigLIP-768 + 4x4 Pixel-Shuffle + Linear Connector)."""

    def __init__(
        self,
        device,
        weights: SmolVLAFoldedWeights,
        preset: C.SmolVLACompiledPreset,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        self.preset = preset
        self.grid = (preset.grid_x, preset.grid_y)
        self.ncol = preset.grid_x
        self.ncores = preset.n_cores
        dram = ttnn.DRAM_MEMORY_CONFIG

        def up_bf16(name: str, t: torch.Tensor):
            return registry.register(
                name,
                ttnn.from_torch(
                    t.to(torch.bfloat16).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=dram,
                ),
            )

        def scratch(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        # Bank-striped arenas: PatchEmbed in bf16, 12L SigLIP + Connector in bfp8 (2x DRAM/NoC BW)
        self.wpatch = registry.register(
            "sv/wpatch",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_patch, C.S_D // 2, 8, _pair_col)]),
                dtype=ttnn.bfloat16,
            ),
        )
        self.wconn = registry.register(
            "sv/wconn",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_conn, C.V_D // 2, 16, _pair_col)]),
                dtype=ttnn.bfloat16,
            ),
        )
        self.ws = []
        svec_tiles = []
        for l, lay in enumerate(weights.siglip_layers):
            a = pack_pair_striped_arena(
                [
                    (lay.w_qkv, C.S_NQKV // 2, 12, _pair_col),
                    (lay.w_o, C.S_D // 2, 12, _pair_col),
                    (lay.w_fc1, C.S_I // 2, 12, _pair_col),
                    (lay.w_fc2, C.S_D // 2, 16, _pair_col),
                ]
            )
            self.ws.append(registry.register(f"sv/ws_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat16)))
            svec_tiles.append(
                torch.cat(
                    [
                        row_bcast_tiles(lay.b_qkv),
                        row_bcast_tiles(lay.b_o),
                        row_bcast_tiles(lay.b_fc1),
                        row_bcast_tiles(lay.b_fc2),
                    ],
                    dim=0,
                )
            )
        # Stack all layer bias tiles: [12 * 216, 32, 32] -> [12 * 216 * 32, 32]
        svec_2d = torch.cat(svec_tiles, dim=0).reshape(-1, TILE)
        self.svec = up_bf16("sv/svec", svec_2d)
        self.bconn = up_bf16("sv/bconn", row_bcast_tiles(weights.b_conn).reshape(-1, TILE))
        self.pos = up_bf16("sv/pos", weights.pos_plus_b_patch)
        self.consts = registry.register("sv/consts", make_constants_tensor(device))

        # DRAM scratch (reused across cameras inside the single persistent launch)
        self.x_s = scratch("sv/x_s", [C.PATCHES_PER_CAM, 768], ttnn.float32)
        self.xn_s = scratch("sv/xn_s", [C.PATCHES_PER_CAM, 768], ttnn.bfloat16)
        self.qkv_s = scratch("sv/qkv_s", [C.PATCHES_PER_CAM, 2304], ttnn.bfloat16)
        self.ctx_s = scratch("sv/ctx_s", [C.PATCHES_PER_CAM, 768], ttnn.bfloat16)
        self.h_s = scratch("sv/h_s", [C.PATCHES_PER_CAM, 3072], ttnn.bfloat16)
        self.shuf_s = scratch("sv/shuf_s", [C.TOKENS_PER_CAM, 12288], ttnn.bfloat16)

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
        ifxy = self._noc[(y, 9)] if y < 8 else (0, 0)
        hub = self._noc[(self.ncol - 1, 9)]
        rowy = self._noc[(0, x)][1] if (y == 9 and x < 8) else 0
        g = self._rect((0, 0), (self.ncol - 1, 9))
        return [
            x,
            y,
            y * self.ncol + x,
            wf[0],
            wf[1],
            ifxy[0],
            ifxy[1],
            hub[0],
            hub[1],
            self._noc[(x, 0)][0],
            rowy,
            self._noc[(0, 0)][0],
            self._noc[(self.ncol - 1, 0)][0],
            g[0],
            g[1],
            g[2],
            g[3],
            *[self._noc[(x, yy)][1] for yy in range(10)],
        ]

    def _common_args(self, im2col, x_v) -> List[int]:
        addr = lambda t: int(t.buffer_address())
        c = [
            addr(im2col),
            addr(self.x_s),
            addr(self.xn_s),
            addr(self.qkv_s),
            addr(self.ctx_s),
            addr(self.h_s),
            addr(self.shuf_s),
            addr(x_v),
            addr(self.pos),
            addr(self.svec),
            addr(self.bconn),
            addr(self.consts),
            addr(self.wpatch),
            addr(self.wconn),
            *[addr(t) for t in self.ws],
            *[self._noc[(x, 0)][0] for x in range(self.ncol)],
        ]
        return c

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
        for idx in (CB_IN0, CB_W16, CB_S16, CB_O16, CB_Q, CB_KV, CB_SS, CB_M, CB_OP, CB_PM):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_PART, CB_O32, CB_X32, CB_SCR, CB_R, CB_PL, CB_D):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        return cbs

    def program(self, im2col, x_v):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.preset.num_cameras,
            f32_bits(C.S_LN_EPS),
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.x_s).get_compile_time_args(),
        ]
        common = self._common_args(im2col, x_v)
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_empty[x][y] = []

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_PART, CB_PL):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("SMOL_NCOL", str(self.ncol)),
            ("SMOL_MM_FID", str(self.preset.mm_fidelity)),
            ("SMOL_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=SV_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=SV_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=SV_KERNELS["trisc"],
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

    def io_tensors(self, im2col, x_v) -> List:
        return [
            im2col,
            x_v,
            self.x_s,
            self.xn_s,
            self.qkv_s,
            self.ctx_s,
            self.h_s,
            self.shuf_s,
            self.pos,
            self.svec,
            self.bconn,
            self.consts,
            self.wpatch,
            self.wconn,
            *self.ws,
        ]

    def run(self, im2col, x_v) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(im2col, x_v), self.program(im2col, x_v))
