"""Stage 1 (``NAT_VISION``) host driver: 12L SigLIP2-768 + PostLN + 2x2 Pixel-Unshuffle + 2-layer MLP Projector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    kernel_source_digest,
    upload_bank_striped_arena,
)
from . import config as C
from .weights import NATVLAWeights, pack_pair_striped_arena, row_bcast_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
NV_KERNELS = {r: str(KDIR / f"nv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match nv_defs.hpp
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_IN08, CB_X32, CB_R, CB_Q, CB_KV = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
CB_O16, CB_O32, CB_O8, CB_SCR, CB_SS, CB_M, CB_PL = 10, 11, 12, 13, 14, 15, 16
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 17, 18, 19, 20
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 786_432  # 768 KB (leaves >500 KB L1 headroom!)


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def make_nat_constants_tensor(device) -> Any:
    """Create the 7-tile constant tensor (ONES, IDENT, ZERO, S1, S2, T1, T2) shared across Stages 1 & 2."""
    import ttnn

    ones = torch.ones(TILE, TILE, dtype=torch.float32)
    ident = torch.eye(TILE, dtype=torch.float32)
    zero = torch.zeros(TILE, TILE, dtype=torch.float32)
    s1 = torch.zeros(TILE, TILE, dtype=torch.float32)
    s2 = torch.zeros(TILE, TILE, dtype=torch.float32)
    t1 = torch.zeros(TILE, TILE, dtype=torch.float32)
    t2 = torch.zeros(TILE, TILE, dtype=torch.float32)
    for r in range(TILE):
        if r >= 1:
            s1[r, r - 1] = 1.0
        if r >= 2:
            s2[r, r - 2] = 1.0
    t1[0, 31] = 1.0
    t2[0, 30] = 1.0
    t2[1, 31] = 1.0
    cat = torch.cat([ones, ident, zero, s1, s2, t1, t2], dim=1).to(torch.bfloat16)
    return ttnn.from_torch(
        cat.reshape(1, 1, TILE, 7 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class NATVisionProgram:
    """Persistent ``NAT_VISION`` stage (batched 12L SigLIP2-768 + PostLN + 2x2 Pixel-Unshuffle + Projector)."""

    def __init__(
        self,
        device,
        weights: NATVLAWeights,
        preset: C.NATVLACompiledPreset,
        registry: PersistentBufferRegistry,
        consts: Any = None,
    ) -> None:
        import ttnn

        self.device = device
        self.preset = preset
        self.ncol = preset.grid_x
        self.bat_cams = 2 if preset.num_cameras == 2 else 1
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

        # Column-staggered 8-bank weight arenas
        self.wpatch = registry.register(
            "nv/wpatch",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_patch, C.S_D // 2, 8, _pair_col)], dtype=torch.bfloat16, ncol=self.ncol),
                dtype=ttnn.bfloat16,
            ),
        )
        self.wproj = registry.register(
            "nv/wproj",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena(
                    [
                        (weights.w_proj1, C.S_PROJ_H // 2, 16, _pair_col),
                        (weights.w_proj2, C.P_D // 2, 16, _pair_col),
                    ],
                    dtype=torch.bfloat16,
                    ncol=self.ncol,
                ),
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
                ],
                dtype=torch.bfloat16,
                ncol=self.ncol,
            )
            self.ws.append(registry.register(f"nv/ws_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat16)))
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
        self.svec = up_bf16("nv/svec", torch.cat(svec_tiles, dim=0).reshape(-1, TILE))
        postln_tiles = torch.cat([row_bcast_tiles(weights.post_ln_w), row_bcast_tiles(weights.post_ln_b)], dim=0)
        self.postln = up_bf16("nv/postln", postln_tiles.reshape(-1, TILE))
        self.bproj1 = up_bf16("nv/bproj1", row_bcast_tiles(weights.b_proj1).reshape(-1, TILE))
        self.bproj2 = up_bf16("nv/bproj2", row_bcast_tiles(weights.b_proj2).reshape(-1, TILE))
        self.pos = up_bf16("nv/pos", weights.pos_plus_b_patch)
        self.consts = consts if consts is not None else registry.register("nv/consts", make_nat_constants_tensor(device))

        # DRAM scratch sized for BAT_CAMS cameras batched in ONE pass
        patches = self.bat_cams * C.PATCHES_PER_CAM
        tokens = self.bat_cams * C.TOKENS_PER_CAM
        self.x_s = scratch("nv/x_s", [patches, C.S_HIDDEN], ttnn.float32)
        self.xn_s = scratch("nv/xn_s", [patches, C.S_HIDDEN], ttnn.bfloat16)
        self.xn_s8 = scratch("nv/xn_s8", [patches, C.S_HIDDEN], ttnn.bfloat8_b)
        self.qkv_s = scratch("nv/qkv_s", [patches, 3 * C.S_HIDDEN], ttnn.bfloat16)
        self.ctx_s = scratch("nv/ctx_s", [patches, C.S_HIDDEN], ttnn.bfloat16)
        self.h_s = scratch("nv/h_s", [patches, 3072], ttnn.bfloat16)
        self.shuf_s = scratch("nv/shuf_s", [tokens, C.S_SHUF_DIM], ttnn.bfloat16)
        self.shuf_n = scratch("nv/shuf_n", [tokens, C.S_SHUF_DIM], ttnn.bfloat16)
        self.proj_h = scratch("nv/proj_h", [tokens, C.S_PROJ_HIDDEN], ttnn.bfloat16)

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

    def _common_args(self, patch_in, vis_out) -> List[int]:
        addr = lambda t: int(t.buffer_address())
        return [
            addr(patch_in),
            addr(vis_out),
            addr(self.x_s),
            addr(self.xn_s),
            addr(self.xn_s8),
            addr(self.qkv_s),
            addr(self.ctx_s),
            addr(self.h_s),
            addr(self.shuf_s),
            addr(self.shuf_n),
            addr(self.proj_h),
            addr(self.pos),
            addr(self.svec),
            addr(self.postln),
            addr(self.bproj1),
            addr(self.bproj2),
            addr(self.consts),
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
            cbd(3 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
            cbd(T8, CB_W8, bfp8, T8),
            cbd(T8, CB_IN08, bfp8, T8),
            cbd(T8, CB_O8, bfp8, T8),
        ]
        for idx in (CB_IN0, CB_W16, CB_S16, CB_Q, CB_KV, CB_O16, CB_SS, CB_M):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_X32, CB_R, CB_O32, CB_SCR, CB_PL):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        return cbs

    def program(self, patch_in, vis_out):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.preset.num_cameras,
            f32_bits(C.S_LN_EPS),
            f32_bits(C.S_PROJ_LN_EPS),
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.x_s).get_compile_time_args(),
        ]
        common = self._common_args(patch_in, vis_out)
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_empty[x][y] = []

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

        kver = kernel_source_digest([KDIR / "nat_common.hpp", KDIR / "nv_defs.hpp", *NV_KERNELS.values()])
        defines = [
            ("NAT_NCOL", str(self.ncol)),
            ("NAT_MM_FID", str(self.preset.mm_fidelity)),
            ("NAT_ATT_FID", str(self.preset.att_fidelity)),
            ("NAT_KVER", f"0x{kver[:8]}"),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=NV_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=NV_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=NV_KERNELS["trisc"],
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

    def io_tensors(self, patch_in, vis_out) -> List:
        return [
            patch_in,
            vis_out,
            self.x_s,
            self.xn_s,
            self.xn_s8,
            self.qkv_s,
            self.ctx_s,
            self.h_s,
            self.shuf_s,
            self.shuf_n,
            self.proj_h,
            self.pos,
            self.svec,
            self.postln,
            self.bproj1,
            self.bproj2,
            self.consts,
            self.wpatch,
            self.wproj,
            *self.ws,
        ]

    def run(self, patch_in, vis_out) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(patch_in, vis_out), self.program(patch_in, vis_out))
