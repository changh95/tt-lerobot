"""Stage 1 (``EVO_VISION``) host driver: Batched multi-cam InternViT-300M (24L) + 2x2 Pixel-Shuffle + Projector.

Optimizations:
  - Batches all ``num_cameras`` cameras into ONE single persistent pass (halves weight reads 662 MB -> 331 MB
    and halves global barriers 394 -> 173!) using ``mm_r_sub`` sub-blocks (4 rows/sub-block = 8 DST tiles)
  - Unfuses split ``W_VFC2A/B`` into ONE 4-quarter K-streamed ``W_VFC2`` op with ``bfp8`` ``H_S`` (eliminates
    48 barriers + 405 MB redundant fp32 residual RMW + halves H_S DRAM traffic!)
  - ``PIECE_32 = 8`` doubles distributed ``in0_source`` DRAM readers (18 -> 36 cores!)
  - 2-cam ``W_VATTN`` (32 heads x 3 contiguous adjacent groups = 96 cores, 11 rows/core, 1-2 hop locality!)
  - Zero-exchange 66-core ``W_VLN1/2`` (``NCG_V = 1`` for 2 cams), ``bfp8`` projector weights, double-buffered ``W_PSHUF``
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
from .weights import Evo1FoldedWeights, pack_pair_striped_arena, row_bcast_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
EV_KERNELS = {r: str(KDIR / f"ev_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match ev_defs.hpp
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32 = 0, 1, 2, 3, 4
CB_O16, CB_O32, CB_X32, CB_SCR, CB_R = 5, 6, 7, 8, 9
CB_Q, CB_KV, CB_SS, CB_M, CB_OP, CB_PM, CB_PL, CB_D = 10, 11, 12, 13, 14, 15, 16, 17
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 18, 19, 20, 21
CB_IN08, CB_O8, CB_PART = 22, 23, 24
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096
# 960 KB arena fits 2-cam batched ops + 2-slot bfp8 W_VFC2 K-streaming with >250 KB L1 headroom!
ARENA_BYTES = 983_040


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def make_constants_tensor(device) -> Any:
    """4 constant bf16 tiles: [ONES, IDENT, ZERO, VMASK (col 0 = 0, cols 1..31 = -1e4)]."""
    import ttnn

    vmask = torch.full((TILE, TILE), -1e4, dtype=torch.float32)
    vmask[:, 0] = 0.0
    t = torch.cat([torch.ones(TILE, TILE), torch.eye(TILE), torch.zeros(TILE, TILE), vmask], dim=1).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 4 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class EvoVisionProgram:
    """Persistent batched multi-cam ``EVO_VISION`` stage (24L InternViT-300M + 2x2 Pixel-Shuffle + MLP Projector)."""

    def __init__(
        self,
        device,
        weights: Evo1FoldedWeights,
        preset: C.Evo1CompiledPreset,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.preset = preset
        self.ncol = preset.grid_x
        self.ncores = preset.n_cores
        self.num_cams = preset.num_cameras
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

        # Bank-striped arenas: PatchEmbed in bf16, 24L InternViT + Projector in bfp8 (2x DRAM/NoC BW)
        # PIECE_32 = 8 (4 in0 readers/row!), W_VFC2 packed as 4 K-quarters (each 1024 rows = 32 tiles, piece=8)
        self.wpatch = registry.register(
            "ev/wpatch",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_patch, C.V_D // 2, 4, _pair_col)]),
                dtype=ttnn.bfloat16,
            ),
        )
        self.wproj1 = registry.register(
            "ev/wproj1",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_proj1, C.P_D // 2, 16, _pair_col)]),
                dtype=ttnn.bfloat8_b,
            ),
        )
        self.wproj2 = registry.register(
            "ev/wproj2",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_proj2, C.P_D // 2, 7, _pair_col)]),
                dtype=ttnn.bfloat8_b,
            ),
        )

        self.wv = []
        vvec_tiles = []
        fc2_chunks = 2 if self.num_cams <= 2 else 4
        fc2_rows = 4096 // fc2_chunks
        col1_mode = self.num_cams <= 2
        vo_np, vo_fn = (C.V_D, None) if col1_mode else (C.V_D // 2, _pair_col)
        for l, lay in enumerate(weights.vision_layers):
            ops = [
                (lay.w_qkv, C.V_NQKV // 2, 8, _pair_col),
                (lay.w_o, vo_np, 8, vo_fn),
                (lay.w_fc1, C.V_I // 2, 8, _pair_col),
                *[
                    (lay.w_fc2[kb * fc2_rows : (kb + 1) * fc2_rows, :].contiguous(), vo_np, 8, vo_fn)
                    for kb in range(fc2_chunks)
                ],
            ]
            a = pack_pair_striped_arena(ops)
            self.wv.append(registry.register(f"ev/wv_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat8_b)))
            vvec_tiles.append(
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
        self.vvec = up_bf16("ev/vvec", torch.cat(vvec_tiles, dim=0).reshape(-1, TILE))
        self.bproj1 = up_bf16("ev/bproj1", row_bcast_tiles(weights.b_proj1).reshape(-1, TILE))
        self.bproj2 = up_bf16("ev/bproj2", row_bcast_tiles(weights.b_proj2).reshape(-1, TILE))
        self.pos = up_bf16("ev/pos", weights.pos_plus_b_patch)
        self.consts = consts if consts is not None else registry.register("ev/consts", make_constants_tensor(device))

        # Batched multi-cam DRAM scratch (bf16 X_S/SHUF_S matching native InternViT bf16 residual; bfp8 XN_S/CTX_S/H_S!)
        v_rows_all = self.num_cams * C.V_M * TILE  # 2 * 1056 = 2112
        shuf_rows_all = self.num_cams * C.TOKENS_PER_CAM  # 2 * 256 = 512
        self.x_s = scratch("ev/x_s", [v_rows_all, C.V_HIDDEN], ttnn.bfloat16)
        self.xn_s = scratch("ev/xn_s", [v_rows_all, C.V_HIDDEN], ttnn.bfloat8_b)
        self.qkv_s = scratch("ev/qkv_s", [v_rows_all, 3 * C.V_HIDDEN], ttnn.bfloat8_b)
        self.ctx_s = scratch("ev/ctx_s", [v_rows_all, C.V_HIDDEN], ttnn.bfloat8_b)
        self.h_s = scratch("ev/h_s", [v_rows_all, 4096], ttnn.bfloat8_b)
        self.shuf_s = scratch("ev/shuf_s", [shuf_rows_all, 4096], ttnn.bfloat16)
        self.shuf_n = scratch("ev/shuf_n", [shuf_rows_all, 4096], ttnn.bfloat16)
        self.p1_s = scratch("ev/p1_s", [shuf_rows_all, C.P_HIDDEN], ttnn.bfloat16)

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

    def _common_args(self, im2col, vis_out) -> List[int]:
        addr = lambda t: int(t.buffer_address())
        return [
            addr(im2col),
            addr(self.x_s),
            addr(self.xn_s),
            addr(self.qkv_s),
            addr(self.ctx_s),
            addr(self.h_s),
            addr(self.shuf_s),
            addr(self.shuf_n),
            addr(self.p1_s),
            addr(vis_out),
            addr(self.pos),
            addr(self.vvec),
            addr(self.bproj1),
            addr(self.bproj2),
            addr(self.consts),
            addr(self.wpatch),
            addr(self.wproj1),
            addr(self.wproj2),
            *[addr(t) for t in self.wv],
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
            cbd(T8, CB_W8, bfp8, T8),
            cbd(T8, CB_IN08, bfp8, T8),
            cbd(T8, CB_O8, bfp8, T8),
            cbd(T8, CB_Q, bfp8, T8),
            cbd(T8, CB_KV, bfp8, T8),
        ]
        for idx in (CB_IN0, CB_W16, CB_S16, CB_O16, CB_SS, CB_M, CB_OP, CB_PM, CB_S32, CB_X32):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_O32, CB_SCR, CB_R, CB_PL, CB_D, CB_PART):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        return cbs

    def program(self, im2col, vis_out):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.preset.num_cameras,
            f32_bits(C.V_LN_EPS),
            f32_bits(C.V_PROJ_LN_EPS),
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.x_s).get_compile_time_args(),
        ]
        common = self._common_args(im2col, vis_out)
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_empty[x][y] = []

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_PL, CB_PART):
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
            *self.preset.extra_defines,
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=EV_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=EV_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=EV_KERNELS["trisc"],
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

    def io_tensors(self, im2col, vis_out) -> List:
        return [
            im2col,
            vis_out,
            self.x_s,
            self.xn_s,
            self.qkv_s,
            self.ctx_s,
            self.h_s,
            self.shuf_s,
            self.shuf_n,
            self.p1_s,
            self.pos,
            self.vvec,
            self.bproj1,
            self.bproj2,
            self.consts,
            self.wpatch,
            self.wproj1,
            self.wproj2,
            *self.wv,
        ]

    def run(self, im2col, vis_out) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(im2col, vis_out), self.program(im2col, vis_out))
