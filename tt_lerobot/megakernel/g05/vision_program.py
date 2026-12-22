"""Stage 1 (``G05_VISION``) host driver: weight arenas, DRAM scratch, & persistent ``ttnn.generic_op``."""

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
from .weights import G05FoldedWeights, pack_pair_striped_arena, row_bcast_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
GV_KERNELS = {r: str(KDIR / f"gv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match gv_defs.hpp
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_O16, CB_O32 = 0, 1, 2, 3, 4, 5, 6
CB_X32, CB_SCR, CB_R, CB_Q, CB_KV, CB_SS, CB_M, CB_PL = 7, 8, 9, 10, 11, 12, 13, 14
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 15, 16, 17, 18
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def make_g05_constants_tensor(device) -> Any:
    """Build 12 constant ``[32, 32]`` bf16 tiles shared across Stages 1, 2, 3.

    Indices match ``g05_common.hpp``:
      0: ONES, 1: IDENT, 2: ZERO,
      3..5: S1, S2, S3 (sub-diagonal shifts by 1, 2, 3),
      6..8: T1, T2, T3 (prev-tile wrap by 1, 2, 3),
      9: L_ONES (lower-triangular ones r >= c),
      10: LAST_ROW (col 31 = 1.0 -> LAST_ROW @ X broadcasts row 31),
      11: UP_NEG (strictly upper triangular r < c = -1e4, else 0.0).
    """
    import ttnn

    ones = torch.ones(TILE, TILE, dtype=torch.float32)
    ident = torch.eye(TILE, dtype=torch.float32)
    zero = torch.zeros(TILE, TILE, dtype=torch.float32)
    shifts = []
    wraps = []
    for k in (1, 2, 3):
        s = torch.zeros(TILE, TILE, dtype=torch.float32)
        for r in range(k, TILE):
            s[r, r - k] = 1.0
        shifts.append(s)
        w = torch.zeros(TILE, TILE, dtype=torch.float32)
        for r in range(k):
            w[r, TILE - k + r] = 1.0
        wraps.append(w)
    l_ones = torch.tril(torch.ones(TILE, TILE, dtype=torch.float32))
    last_row = torch.zeros(TILE, TILE, dtype=torch.float32)
    last_row[:, TILE - 1] = 1.0
    up_neg = torch.triu(torch.full((TILE, TILE), -1e4, dtype=torch.float32), diagonal=1)

    tiles = [ones, ident, zero, *shifts, *wraps, l_ones, last_row, up_neg]
    cat = torch.cat(tiles, dim=1).to(torch.bfloat16).reshape(1, 1, TILE, len(tiles) * TILE).contiguous()
    return ttnn.from_torch(cat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


class G05VisionProgram:
    """Persistent ``G05_VISION`` stage (batched 24L Qwen3.5 Vision Tower + 2x2 PatchMerger)."""

    def __init__(
        self,
        device,
        weights: G05FoldedWeights,
        preset: C.G05CompiledPreset,
        registry: PersistentBufferRegistry,
        consts: Any | None = None,
    ) -> None:
        import ttnn

        self.device = device
        self.preset = preset
        self.ncol = preset.grid_x
        self.num_cams = preset.num_cameras
        self.arena_bytes = 917_504 if self.num_cams <= 2 else 1_179_648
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

        # PatchEmbed & Merger MLP in bf16; 24 Vision Blocks in bfp8 (2x DRAM/NoC BW)
        self.wpatch = registry.register(
            "gv/wpatch",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_patch, C.V_D // 2, 16, _pair_col)], dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
            ),
        )
        self.wmfc1 = registry.register(
            "gv/wmfc1",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_mfc1, C.V_I // 2, 16, _pair_col)], dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
            ),
        )
        self.wmfc2 = registry.register(
            "gv/wmfc2",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_mfc2, C.V_OUT_D // 2, 16, _pair_col)], dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
            ),
        )

        self.wb = []
        vvec_tiles = []
        for l, lay in enumerate(weights.vision_layers):
            a = pack_pair_striped_arena(
                [
                    (lay.w_qkv, C.V_NQKV // 2, 16, _pair_col),
                    (lay.w_o, C.V_D // 2, 16, _pair_col),
                    (lay.w_fc1, C.V_I // 2, 16, _pair_col),
                    (lay.w_fc2, C.V_D // 2, 16, _pair_col),
                ],
                dtype=torch.float32,
            )
            self.wb.append(registry.register(f"gv/wb_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat8_b)))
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

        self.vvec = up_bf16("gv/vvec", torch.cat(vvec_tiles, dim=0).reshape(-1, TILE))
        self.bmfc1 = up_bf16("gv/bmfc1", row_bcast_tiles(weights.b_mfc1).reshape(-1, TILE))
        self.bmfc2 = up_bf16("gv/bmfc2", row_bcast_tiles(weights.b_mfc2).reshape(-1, TILE))
        self.pos = up_bf16("gv/pos", weights.pos_plus_b_patch)
        self.cos = up_bf16("gv/cos", weights.cos_vis)
        self.sin = up_bf16("gv/sin", weights.sin_vis_signed)
        self.consts = consts if consts is not None else registry.register("gv/consts", make_g05_constants_tensor(device))

        # Batched DRAM scratch across all NUM_CAMS cameras
        p_rows = self.num_cams * C.PATCHES_PER_CAM
        m_rows = self.num_cams * C.TOKENS_PER_CAM
        self.x_s = scratch("gv/x_s", [p_rows, C.V_HIDDEN], ttnn.float32)
        self.xn_s = scratch("gv/xn_s", [p_rows, C.V_HIDDEN], ttnn.bfloat16)
        self.q_s = scratch("gv/q_s", [self.num_cams * C.V_HEADS * C.PATCHES_PER_CAM, C.V_HD_DIM], ttnn.bfloat16)
        self.k_s = scratch("gv/k_s", [self.num_cams * C.V_HEADS * C.PATCHES_PER_CAM, C.V_HD_DIM], ttnn.bfloat16)
        self.v_s = scratch("gv/v_s", [self.num_cams * C.V_HEADS * C.PATCHES_PER_CAM, C.V_HD_DIM], ttnn.bfloat16)
        self.ctx_s = scratch("gv/ctx_s", [p_rows, C.V_HIDDEN], ttnn.bfloat16)
        self.h_s = scratch("gv/h_s", [p_rows, 4096], ttnn.bfloat16)
        self.shuf_s = scratch("gv/shuf_s", [m_rows, 4096], ttnn.bfloat16)
        self.mh_s = scratch("gv/mh_s", [m_rows, 4096], ttnn.bfloat16)
        self.vis_out = scratch("gv/vis_out", [m_rows, C.V_OUT_DIM], ttnn.float32)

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

    def _common_args(self, patches, vis_out) -> List[int]:
        addr = lambda t: int(t.buffer_address())
        return [
            addr(patches),
            addr(self.x_s),
            addr(self.xn_s),
            addr(self.q_s),
            addr(self.k_s),
            addr(self.v_s),
            addr(self.ctx_s),
            addr(self.h_s),
            addr(self.shuf_s),
            addr(self.mh_s),
            addr(vis_out),
            addr(self.pos),
            addr(self.cos),
            addr(self.sin),
            addr(self.vvec),
            addr(self.bmfc1),
            addr(self.bmfc2),
            addr(self.consts),
            addr(self.wpatch),
            addr(self.wmfc1),
            addr(self.wmfc2),
            *[addr(t) for t in self.wb],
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
        for idx in (CB_IN0, CB_W16, CB_S16, CB_O16, CB_Q, CB_KV, CB_SS, CB_M):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_O32, CB_X32, CB_SCR, CB_R, CB_PL):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(self.arena_bytes, CB_ARENA, bf16, self.arena_bytes))
        return cbs

    def program(self, patches, vis_out=None):
        import ttnn

        vo = self.vis_out if vis_out is None else vis_out
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.num_cams,
            f32_bits(C.V_LN_EPS),
            self.arena_bytes,
            *ttnn.TensorAccessorArgs(self.x_s).get_compile_time_args(),
        ]
        common = self._common_args(patches, vo)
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

        kver = kernel_source_digest([KDIR / "g05_common.hpp", KDIR / "gv_defs.hpp", *GV_KERNELS.values()])
        defines = [
            ("G05_NCOL", str(self.ncol)),
            ("G05_MM_FID", str(self.preset.mm_fidelity)),
            ("G05_ATT_FID", str(self.preset.att_fidelity)),
            ("G05_KVER", f"0x{kver[:8]}"),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=GV_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=GV_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=GV_KERNELS["trisc"],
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

    def io_tensors(self, patches, vis_out=None) -> List:
        vo = self.vis_out if vis_out is None else vis_out
        return [
            patches,
            vo,
            self.x_s,
            self.xn_s,
            self.q_s,
            self.k_s,
            self.v_s,
            self.ctx_s,
            self.h_s,
            self.shuf_s,
            self.mh_s,
            self.pos,
            self.cos,
            self.sin,
            self.vvec,
            self.bmfc1,
            self.bmfc2,
            self.consts,
            self.wpatch,
            self.wmfc1,
            self.wmfc2,
            *self.wb,
        ]

    def run(self, patches, vis_out=None) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(patches, vis_out), self.program(patches, vis_out))
