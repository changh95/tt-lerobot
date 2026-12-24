"""Stage 1 (``MOLMO_VISION``) host driver: 2-Cam Batched 25L SigLIP-1152 + 2x2 AttnPool + SwiGLU Projector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import (
    N_DRAM_BANKS,
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .weights import MolmoAct2FoldedWeights, pack_pair_striped_arena, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
MV_KERNELS = {r: str(KDIR / f"mv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match mv_defs.hpp (26 CBs: 0..25)
CB_IN0, CB_IN08, CB_W8, CB_W16, CB_S16, CB_RES16 = 0, 1, 2, 3, 4, 5
CB_O16, CB_O8, CB_O32, CB_X16, CB_SCR, CB_R = 6, 7, 8, 9, 10, 11
CB_Q, CB_Q8, CB_KV, CB_KV8, CB_SS, CB_M, CB_OP, CB_PL, CB_D, CB_D32 = 12, 13, 14, 15, 16, 17, 18, 19, 20, 21
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 22, 23, 24, 25
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096
# Worst L1 op is 2-cam batched W_PKV (~1,116 KB); 1,152 KiB leaves >160 KiB headroom in 1,395,712 B L1!
ARENA_BYTES = 1_179_648


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def _proj_gu_col(p: int, t: int) -> int:
    return p + C.P_PROJ_I * t  # [w3(304) | w1(304)]


def _pack_ct1_striped_arena(
    ops_spec: Sequence[Tuple[torch.Tensor, int, int]],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Pack ``ct=1`` matmul ops ``[(w_kn, n_cols, piece)]`` into one 8-bank striped ``[8, T_per_bank, 32, 32]`` arena."""
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for w_kn, n_cols, piece in ops_spec:
        wt = w_tiles(w_kn.to(dtype))  # [Kt, Nt, 32, 32]
        kt = wt.shape[0]
        assert kt % piece == 0 and wt.shape[1] == n_cols, (wt.shape, n_cols, piece)
        nq = kt // piece
        total_pages = n_cols * nq
        pages_per_bank = (total_pages + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        region = torch.zeros(N_DRAM_BANKS, pages_per_bank, piece, TILE, TILE, dtype=dtype)
        for p in range(n_cols):
            for q in range(nq):
                g = p * nq + q
                region[g % N_DRAM_BANKS, g // N_DRAM_BANKS] = wt[q * piece : (q + 1) * piece, p]
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(region[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


def make_vision_constants_tensor(device) -> Any:
    """4 bf16 constant tiles: [ONES, IDENT, ZERO, VMASK22 (cols 0..24 = 0, cols 25..31 = -1e4)]."""
    import ttnn

    vmask22 = torch.full((TILE, TILE), -1e4, dtype=torch.float32)
    vmask22[:, :25] = 0.0  # 729 = 22 * 32 + 25
    t = torch.cat(
        [torch.ones(TILE, TILE), torch.eye(TILE), torch.zeros(TILE, TILE), vmask22],
        dim=1,
    ).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 4 * TILE).contiguous(),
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


class MolmoVisionProgram:
    """Persistent 2-Camera Batched ``MOLMO_VISION`` stage (25L SigLIP-1152 + 2x2 AttnPool + SwiGLU Projector)."""

    def __init__(
        self,
        device,
        weights: MolmoAct2FoldedWeights,
        preset: C.MolmoAct2CompiledPreset,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        self.preset = preset
        self.ncol = preset.grid_x
        self.ncores = preset.n_cores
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

        def scratch(name: str, shape: List[int], dtype, layout=ttnn.TILE_LAYOUT):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, dram),
            )

        # PatchEmbed in bf16 (ct=1, 1.4 MB); Pool2D + SwiGLU Projector in bfp8 (2x BW, streamed ONCE for 2 cams!)
        self.wpatch = registry.register(
            "mv/wpatch",
            upload_bank_striped_arena(
                device,
                _pack_ct1_striped_arena([(weights.w_patch, C.S_D, 19)]),
                dtype=ttnn.bfloat16,
            ),
        )
        self.wpq = registry.register(
            "mv/wpq",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_pq, C.S_DCTX // 2, 12, _pair_col)]),
                dtype=ttnn.bfloat8_b,
            ),
        )
        self.wpkv = registry.register(
            "mv/wpkv",
            upload_bank_striped_arena(
                device,
                _pack_ct1_striped_arena([(weights.w_pkv, 2 * C.S_DCTX, 12)]),
                dtype=ttnn.bfloat8_b,
            ),
        )
        self.wpo = registry.register(
            "mv/wpo",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_po, C.S_D // 2, 16, _pair_col)]),
                dtype=ttnn.bfloat8_b,
            ),
        )
        self.wpgu = registry.register(
            "mv/wpgu",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_proj_gu, C.P_PROJ_I, 12, _proj_gu_col)]),
                dtype=ttnn.bfloat8_b,
            ),
        )
        self.wpw2 = registry.register(
            "mv/wpw2",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_proj_w2, C.V_D // 2, 38, _pair_col)]),  # piece=38 -> MM_R!
                dtype=ttnn.bfloat8_b,
            ),
        )

        # 25L SigLIP-1152 in bfp8 (ct=1 -> nsub=1 for 2-cam rp=6!)
        self.ws = []
        svec_tiles = []
        for l, lay in enumerate(weights.siglip_layers):
            a = _pack_ct1_striped_arena(
                [
                    (lay.w_qkv, C.S_NQKV, 12),
                    (lay.w_o, C.S_D, 16),
                    (lay.w_fc1, C.S_I, 12),
                    (lay.w_fc2, C.S_D, 17),
                ]
            )
            self.ws.append(registry.register(f"mv/ws_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat8_b)))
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
        self.svec = up_bf16("mv/svec", torch.cat(svec_tiles, dim=0).reshape(-1, TILE))
        avec_tiles = torch.cat(
            [
                row_bcast_tiles(weights.b_pq),
                row_bcast_tiles(weights.b_pkv),
                row_bcast_tiles(weights.b_po),
                row_bcast_tiles(weights.b_proj_w2),
            ],
            dim=0,
        )
        self.avec = up_bf16("mv/avec", avec_tiles.reshape(-1, TILE))
        self.pos = up_bf16("mv/pos", weights.pos_plus_b_patch)
        pinvcnt, pmask = C.build_pool2d_static_tensors()
        self.pinvcnt = up_bf16("mv/pinvcnt", pinvcnt)
        self.pmask = up_bf16("mv/pmask", pmask)
        self.consts_vis = registry.register("mv/consts_vis", make_vision_constants_tensor(device))
        self.consts_base = registry.register("mv/consts_base", make_base_constants_tensor(device))

        # DRAM scratch sized for BAT_CAMS (2 cams batched in ONE pass -> 185 ops!)
        v_rows = self.bat_cams * C.S_M * TILE
        p_rows = self.bat_cams * C.P_M * TILE
        pool_rows = self.bat_cams * C.P_POOL_MT * TILE
        self.x_s = scratch("mv/x_s", [v_rows, C.S_HIDDEN], ttnn.bfloat16)
        self.x_l18 = scratch("mv/x_l18", [v_rows, C.S_HIDDEN], ttnn.bfloat16)
        self.xn_s = scratch("mv/xn_s", [v_rows, C.S_HIDDEN], ttnn.bfloat8_b)
        self.qkv_s = scratch("mv/qkv_s", [v_rows, C.S_NQKV * TILE], ttnn.bfloat8_b)
        self.ctx_s = scratch("mv/ctx_s", [v_rows, C.S_DCTX * TILE], ttnn.bfloat8_b)
        self.h_s = scratch("mv/h_s", [v_rows, C.S_I_PAD], ttnn.bfloat8_b)
        self.x_pool = scratch("mv/x_pool", [pool_rows, C.P_IN_D * TILE], ttnn.bfloat16)
        self.q_in = scratch("mv/q_in", [p_rows, C.P_IN_D * TILE], ttnn.bfloat16)
        self.p_q = scratch("mv/p_q", [p_rows, C.S_DCTX * TILE], ttnn.bfloat16)
        self.p_kv = scratch("mv/p_kv", [pool_rows, 2 * C.S_DCTX * TILE], ttnn.bfloat16)
        self.p_ctx = scratch("mv/p_ctx", [p_rows, C.S_DCTX * TILE], ttnn.bfloat16)
        self.p_out = scratch("mv/p_out", [p_rows, C.S_HIDDEN], ttnn.bfloat16)
        self.p_h = scratch("mv/p_h", [p_rows, C.P_PROJ_I * TILE], ttnn.bfloat16)
        self.img_tile = scratch("mv/img_tile", [p_rows, C.V_HIDDEN], ttnn.bfloat16)
        self.img_rm = scratch(
            "mv/img_rm",
            [preset.num_cameras * C.TOKENS_PER_CAM, C.V_HIDDEN],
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
        wf = self._noc[(x, 9)]  # WF_Y = 9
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

    def _common_args(self, im2col) -> List[int]:
        addr = lambda t: int(t.buffer_address())
        return [
            addr(im2col),
            addr(self.x_s),
            addr(self.x_l18),
            addr(self.xn_s),
            addr(self.qkv_s),
            addr(self.ctx_s),
            addr(self.h_s),
            addr(self.x_pool),
            addr(self.q_in),
            addr(self.p_q),
            addr(self.p_kv),
            addr(self.p_ctx),
            addr(self.p_out),
            addr(self.p_h),
            addr(self.img_tile),
            addr(self.img_rm),
            addr(self.pos),
            addr(self.svec),
            addr(self.avec),
            addr(self.pinvcnt),
            addr(self.pmask),
            addr(self.consts_vis),
            addr(self.wpatch),
            addr(self.wpq),
            addr(self.wpkv),
            addr(self.wpo),
            addr(self.wpgu),
            addr(self.wpw2),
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
            cbd(4 * T16, CB_CONST, bf16, T16),
            cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
            cbd(2 * OPD_BYTES, CB_OPD, bf16, OPD_BYTES),
        ]
        for idx in (CB_IN08, CB_W8, CB_O8, CB_Q8, CB_KV8):
            cbs.append(cbd(T8, idx, bfp8, T8))
        for idx in (CB_IN0, CB_W16, CB_S16, CB_RES16, CB_O16, CB_X16, CB_Q, CB_KV, CB_SS, CB_M, CB_OP, CB_D):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_O32, CB_SCR, CB_R, CB_PL, CB_D32):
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
        modes[CB_PL] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("MOLMO_NCOL", str(self.ncol)),
            ("MOLMO_MM_FID", str(self.preset.mm_fidelity)),
            ("MOLMO_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=MV_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=MV_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=MV_KERNELS["trisc"],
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
            self.x_l18,
            self.xn_s,
            self.qkv_s,
            self.ctx_s,
            self.h_s,
            self.x_pool,
            self.q_in,
            self.p_q,
            self.p_kv,
            self.p_ctx,
            self.p_out,
            self.p_h,
            self.img_tile,
            self.img_rm,
            self.pos,
            self.svec,
            self.avec,
            self.pinvcnt,
            self.pmask,
            self.consts_vis,
            self.wpatch,
            self.wpq,
            self.wpkv,
            self.wpo,
            self.wpgu,
            self.wpw2,
            *self.ws,
        ]

    def run(self, im2col) -> None:
        import ttnn

        ttnn.generic_op(self.io_tensors(im2col), self.program(im2col))
