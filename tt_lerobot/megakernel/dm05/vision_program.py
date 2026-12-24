"""Stage 1 (``DM05_VISION``) host driver v2: 2-cam batched single pass, ct=1 bfp8 SigLIP, 96-core FlashAttn."""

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
from .weights import DM05FoldedWeights, pack_general_striped_arena, row_bcast_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
DV_KERNELS = {r: str(KDIR / f"dv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match dv_defs.hpp
CB_IN0, CB_IN08, CB_W8, CB_W16, CB_S16, CB_S32 = 0, 1, 2, 3, 4, 5
CB_O8, CB_O16, CB_O32, CB_X32, CB_SCR, CB_R = 6, 7, 8, 9, 10, 11
CB_Q, CB_KV, CB_SS, CB_M, CB_OP, CB_PL, CB_D = 12, 13, 14, 15, 16, 17, 18
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 19, 20, 21, 22
OPD_BYTES = 256
SYNC_BYTES = 96 * 16
T8, T16, T32 = 1088, 2048, 4096
# Worst L1 op: W_SFC2 (MM_R ct=1, RPB=8, bfp8 H_S, w_slots=2) = 1,294,464 B; fits in 1,371,136 B with 18 KB headroom!
ARENA_BYTES = 1_294_592


def _ct1_col(p: int, t: int) -> int:
    del t
    return p


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def make_vision_constants_tensor(device) -> Any:
    """5 bf16 constant tiles: [ONES, IDENT, ZERO, P_TOP, P_BOT]."""
    import ttnn

    ptop = torch.zeros(TILE, TILE, dtype=torch.float32)
    pbot = torch.zeros(TILE, TILE, dtype=torch.float32)
    for pw in range(16):
        ptop[pw, 2 * pw] = 0.25
        ptop[pw, 2 * pw + 1] = 0.25
        pbot[16 + pw, 2 * pw] = 0.25
        pbot[16 + pw, 2 * pw + 1] = 0.25
    t = torch.cat(
        [torch.ones(TILE, TILE), torch.eye(TILE), torch.zeros(TILE, TILE), ptop, pbot],
        dim=1,
    ).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 5 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def make_base_constants_tensor(device) -> Any:
    """3 bf16 constant tiles: [ONES, IDENT, ZERO]."""
    import ttnn

    t = torch.cat([torch.ones(TILE, TILE), torch.eye(TILE), torch.zeros(TILE, TILE)], dim=1).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 3 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class DM05VisionProgram:
    """Persistent ``DM05_VISION`` stage v2: 2-camera batched single pass."""

    def __init__(
        self,
        device,
        weights: DM05FoldedWeights,
        preset: C.DM05CompiledPreset,
        registry: PersistentBufferRegistry,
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

        def scratch(name: str, shape: List[int], dtype, layout=ttnn.TILE_LAYOUT):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, dram),
            )

        # Bank-striped arenas: PatchEmbed in bf16 (ct=1); 27L SigLIP (ct=1) & mm_proj (ct=2) in bfp8!
        self.wpatch = registry.register(
            "dv/wpatch",
            upload_bank_striped_arena(
                device,
                pack_general_striped_arena([(weights.w_patch, C.S_D, 1, 19, _ct1_col)]),
                dtype=ttnn.bfloat16,
            ),
        )
        self.wproj = registry.register(
            "dv/wproj",
            upload_bank_striped_arena(
                device,
                pack_general_striped_arena([(weights.w_proj_folded, C.V_D // 2, 2, 12, _pair_col)]),
                dtype=ttnn.bfloat16,
            ),
        )
        self.ws = []
        svec_tiles = []
        for l, lay in enumerate(weights.siglip_layers):
            a = pack_general_striped_arena(
                [
                    (lay.w_qkv, C.S_NQKV, 1, 12, _ct1_col),
                    (lay.w_o, C.S_D, 1, 16, _ct1_col),
                    (lay.w_fc1, C.S_I, 1, 12, _ct1_col),
                    (lay.w_fc2, C.S_D, 1, 17, _ct1_col),
                ]
            )
            self.ws.append(registry.register(f"dv/ws_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat8_b)))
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
        self.svec = up_bf16("dv/svec", torch.cat(svec_tiles, dim=0).reshape(-1, TILE))
        postln_tiles = torch.cat([row_bcast_tiles(weights.post_ln_w), row_bcast_tiles(weights.post_ln_b)], dim=0)
        self.postln = up_bf16("dv/postln", postln_tiles.reshape(-1, TILE))
        self.pos = up_bf16("dv/pos", weights.pos_plus_b_patch)
        self.consts_vis = registry.register("dv/consts_vis", make_vision_constants_tensor(device))
        self.consts_base = registry.register("dv/consts_base", make_base_constants_tensor(device))

        # Batched DRAM scratch (bf16 X_S cuts 1,528 MB -> 764 MB DRAM traffic!)
        bat_patches = self.num_cams * C.PATCHES_PER_CAM
        bat_tokens = self.num_cams * C.TOKENS_PER_CAM
        self.x_s = scratch("dv/x_s", [bat_patches, C.S_HIDDEN], ttnn.bfloat16)
        self.xn_s = scratch("dv/xn_s", [bat_patches, C.S_HIDDEN], ttnn.bfloat16)
        self.xn_s8 = scratch("dv/xn_s8", [bat_patches, C.S_HIDDEN], ttnn.bfloat8_b)
        self.qkv_s = scratch("dv/qkv_s", [bat_patches, C.S_NQKV * TILE], ttnn.bfloat8_b)
        self.ctx_s = scratch("dv/ctx_s", [bat_patches, C.S_DCTX * TILE], ttnn.bfloat8_b)
        self.h_s = scratch("dv/h_s", [bat_patches, C.S_I_PAD], ttnn.bfloat8_b)
        self.pool_s = scratch("dv/pool_s", [bat_tokens, C.S_HIDDEN], ttnn.float32)
        self.pool_n = scratch("dv/pool_n", [bat_tokens, C.S_HIDDEN], ttnn.bfloat16)
        self.img_tile = scratch("dv/img_tile", [bat_tokens, C.V_HIDDEN], ttnn.bfloat16)
        self.img_rm = scratch(
            "dv/img_rm",
            [bat_tokens, C.V_HIDDEN],
            ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )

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

    def _common_args(self, im2col) -> List[int]:
        addr = lambda t: int(t.buffer_address())
        return [
            addr(im2col),
            addr(self.x_s),
            addr(self.xn_s),
            addr(self.xn_s8),
            addr(self.qkv_s),
            addr(self.ctx_s),
            addr(self.h_s),
            addr(self.pool_s),
            addr(self.pool_n),
            addr(self.img_tile),
            addr(self.img_rm),
            addr(self.pos),
            addr(self.svec),
            addr(self.postln),
            addr(self.consts_vis),
            addr(self.wpatch),
            addr(self.wproj),
            *[addr(t) for t in self.ws],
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
            cbd(5 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
        ]
        for idx in (CB_IN08, CB_W8, CB_O8, CB_Q, CB_KV):
            cbs.append(cbd(T8, idx, bfp8, T8))
        for idx in (CB_IN0, CB_W16, CB_S16, CB_S32, CB_O16, CB_SS, CB_M, CB_OP, CB_D):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_O32, CB_X32, CB_SCR, CB_R, CB_PL):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        return cbs

    def program(self, im2col):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.preset.num_cameras,
            f32_bits(C.S_LN_EPS),
            f32_bits(1.0 / float(C.S_HIDDEN)),
            f32_bits(1.0 / float(C.S_HIDDEN * TILE)),
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.x_s).get_compile_time_args(),
        ]
        common = self._common_args(im2col)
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
            ("DM05_NCOL", str(self.ncol)),
            ("DM05_MM_FID", str(self.preset.mm_fidelity)),
            ("DM05_ATT_FID", str(self.preset.att_fidelity)),
        ]
        import os
        if os.environ.get("DM05_DV_PROF") == "1":
            defines.append(("DV_PROF", "1"))
        if os.environ.get("DM05_DV_XN16", "0") == "1":
            defines.append(("DV_XN16", "1"))
        if os.environ.get("DM05_DV_ATT_LOFI", "1") == "1":
            defines.append(("DV_ATT_LOFI", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=DV_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=DV_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=DV_KERNELS["trisc"],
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

    def io_tensors(self, im2col) -> List:
        return [
            im2col,
            self.x_s,
            self.xn_s,
            self.xn_s8,
            self.qkv_s,
            self.ctx_s,
            self.h_s,
            self.pool_s,
            self.pool_n,
            self.img_tile,
            self.img_rm,
            self.pos,
            self.svec,
            self.postln,
            self.consts_vis,
            self.wpatch,
            self.wproj,
            *self.ws,
        ]

    def run(self, im2col) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(im2col), self.program(im2col))
