"""Stage 1 (``EO1_VISION``) host driver: PatchEmbed + 32L Qwen2.5-VL-3B ViT + 2x2 Merger persistent megakernel."""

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
from .weights import (
    EO1FoldedWeights,
    discover_dram_halves,
    pack_we_banklocal_8bank_arena,
)

KDIR = Path(__file__).resolve().parent / "kernels"
EV_KERNELS = {r: str(KDIR / f"ev_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match ev_defs.hpp (28 CBs: 0..27)
CB_IN0, CB_IN08, CB_W8, CB_W16, CB_BIAS = 0, 1, 2, 3, 4
CB_O16, CB_O8, CB_STAT, CB_R, CB_SCR = 5, 6, 7, 8, 9
CB_QKV_R, CB_G_TMP, CB_Q8, CB_KV8, CB_MSK = 10, 11, 12, 13, 14
CB_SS, CB_M, CB_PL, CB_OP, CB_OACC = 15, 16, 17, 18, 19
CB_CONST, CB_SYNC, CB_XRES, CB_ROPE, CB_GAM, CB_HOWN, CB_META, CB_ARENA = 20, 21, 22, 23, 24, 25, 26, 27

T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 921_600
SYNC_BYTES = 64 * 16
META_BYTES = 64
GAM_BYTES = (2 * C.V_DEPTH + 1) * 4 * 64  # 65 * 256 = 16,640 B
MSK_TOTAL = 56


def make_vision_constants_tensor(device) -> Any:
    """4 bf16 constant tiles: [ONES, IDENT, ZERO, ROPE_P]."""
    import ttnn

    _, p_rope = C.make_vision_abc_perm_and_prope()
    t = torch.cat(
        [
            torch.ones(TILE, TILE),
            torch.eye(TILE),
            torch.zeros(TILE, TILE),
            p_rope,
        ],
        dim=1,
    ).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 4 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _gu2_col(p: int, t: int) -> int:
    """Interleaved ct=2 GU pair p -> [up(p), gate(p)] inside w_gu = [gate(110)|up(110)]."""
    return p + C.V_I * (1 - t)


def _pack_vision_gammas(weights: EO1FoldedWeights) -> torch.Tensor:
    rows: List[torch.Tensor] = []
    for blk in weights.vis_blocks:
        rows.append(blk.norm1_w.reshape(C.V_D, TILE))
        rows.append(blk.norm2_w.reshape(C.V_D, TILE))
    rows.append(weights.merger_ln_q.reshape(C.V_D, TILE))
    return torch.cat(rows, dim=0).to(torch.bfloat16).contiguous()


def _pack_vision_biases(weights: EO1FoldedWeights) -> torch.Tensor:
    rows: List[torch.Tensor] = []
    for blk in weights.vis_blocks:
        rows.extend(
            [
                blk.b_qkv.reshape(C.V_NQKV, TILE),  # 144
                blk.b_proj.reshape(C.V_D, TILE),    # 40
                blk.b_gate.reshape(C.V_I, TILE),    # 110
                blk.b_up.reshape(C.V_I, TILE),      # 110
                blk.b_down.reshape(C.V_D, TILE),    # 40
            ]
        )
    rows.extend(
        [
            weights.pe_b.to(torch.bfloat16).reshape(C.V_D, TILE),  # 40
            weights.merger_m0_b.reshape(C.V_MERG_D, TILE),         # 160
            weights.merger_m2_b.reshape(C.V_OUT_D, TILE),          # 64
        ]
    )
    out = torch.cat(rows, dim=0).to(torch.bfloat16).contiguous()
    assert out.shape == (32 * 444 + 40 + 160 + 64, TILE), out.shape
    return out


class EO1VisionProgram:
    """Persistent Stage 1 (``EO1_VISION``) megakernel: PatchEmbed + 32L Qwen2.5-VL-3B ViT + 2x2 Merger."""

    def __init__(
        self,
        device,
        weights: EO1FoldedWeights,
        preset: C.EO1CompiledPreset,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        self.preset = preset
        self.ncol = preset.grid_x
        self.east_x, self.west_banks, self.east_banks = discover_dram_halves(device, ncol=self.ncol)
        dram = ttnn.DRAM_MEMORY_CONFIG

        # 1. PatchEmbed 8-bank bf16 arena (HiFi3 exact uint8->bf16!)
        pe_arena, _ = pack_we_banklocal_8bank_arena(
            [(weights.pe_w, C.V_D, 19, 1, None)],
            ncol=self.ncol,
            east_x=self.east_x,
            west_banks=self.west_banks,
            east_banks=self.east_banks,
            dtype=torch.bfloat16,
        )
        self.wpatch = registry.register(
            "ev/wpatch", upload_bank_striped_arena(device, pe_arena, dtype=ttnn.bfloat16)
        )

        # 2. 32 per-block 8-bank bfp8 arenas [QKV | O | GU | DOWN]
        self.wv: List[Any] = []
        block_offs: List[int] = []
        for l, blk in enumerate(weights.vis_blocks):
            arena, offs = pack_we_banklocal_8bank_arena(
                [
                    (blk.w_qkv, 3 * C.V_HEADS, 40, 1, None),
                    (blk.w_proj, C.V_D, 48, 1, None),
                    (blk.w_gu, C.V_I, 40, 2, _gu2_col),
                    (blk.w_down, C.V_D, 55, 1, None),
                ],
                ncol=self.ncol,
                east_x=self.east_x,
                west_banks=self.west_banks,
                east_banks=self.east_banks,
                dtype=torch.bfloat16,
                subs=[C.V_HD, 1, 1, 1],
            )
            if l == 0:
                block_offs = [o * T8 for o in offs]
            self.wv.append(
                registry.register(f"ev/wv_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
            )
        self.off_o, self.off_gu, self.off_down = block_offs[1], block_offs[2], block_offs[3]

        # 3. Merger 8-bank bfp8 arena [M0 | M2]
        m_arena, m_offs = pack_we_banklocal_8bank_arena(
            [
                (weights.merger_m0_w, C.V_MERG_D // 4, 16, 4, None),
                (weights.merger_m2_w, C.V_OUT_D // 4, 16, 4, None),
            ],
            ncol=self.ncol,
            east_x=self.east_x,
            west_banks=self.west_banks,
            east_banks=self.east_banks,
            dtype=torch.bfloat16,
        )
        self.off_m2 = m_offs[1] * T8
        self.wmerg = registry.register(
            "ev/wmerg", upload_bank_striped_arena(device, m_arena, dtype=ttnn.bfloat8_b)
        )

        # 4. Static weights & dynamic resolution-dependent tables (fixed-address DRAM!)
        self.consts = registry.register("ev/consts", make_vision_constants_tensor(device))
        self.gam = registry.register(
            "ev/gam",
            ttnn.from_torch(
                _pack_vision_gammas(weights),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.bvec = registry.register(
            "ev/bvec",
            ttnn.from_torch(
                _pack_vision_biases(weights),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # Initialize dynamic Vision tables with default 256x256 (18x18) geometry
        default_vt = C.build_two_cam_vision_tables(18, 18, 18, 18)
        self.rope = registry.register(
            "ev/rope",
            ttnn.from_torch(
                default_vt["rope_packed"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
            ),
        )
        self.win_masks = registry.register(
            "ev/win_masks",
            ttnn.from_torch(
                default_vt["win_masks_packed"],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.full_masks = registry.register(
            "ev/full_masks",
            ttnn.from_torch(
                default_vt["full_masks_packed"],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.att_meta = registry.register(
            "ev/att_meta",
            ttnn.from_torch(
                default_vt["att_meta_i32"],
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self._last_res_key: Tuple[int, int, int, int] = (18, 18, 18, 18)

        # 5. Persistent DRAM scratch & output buffers (C_IMG_OUT has 257 rows: 0..255 vision, 256 state_proj!)
        def alloc(name: str, shape: List[int], dtype, layout=ttnn.TILE_LAYOUT):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, dram),
            )

        self.qkv = alloc("ev/qkv", [3 * C.V_HEADS * C.V_M * TILE, C.V_HD * TILE], ttnn.bfloat16)
        self.ctx = alloc("ev/ctx", [C.V_M * TILE, C.V_DCTX * TILE], ttnn.bfloat16)
        self.lnq_out = alloc("ev/lnq_out", [C.V_M * TILE, C.V_HIDDEN], ttnn.bfloat16)
        self.merg_in = alloc("ev/merg_in", [C.V_M_MERG * TILE, C.V_MERG_IN], ttnn.bfloat16)
        self.merg_h = alloc("ev/merg_h", [C.V_M_MERG * TILE, C.V_MERG_IN], ttnn.bfloat16)
        self.m2_tile = alloc("ev/m2_tile", [C.V_M_MERG * TILE, C.V_OUT_HIDDEN], ttnn.bfloat16)
        self.img_out = alloc("ev/img_out", [C.V_IMG_OUT_ROWS, C.V_OUT_HIDDEN], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def upload_vision_tables(self, grid_thw: Tuple[Tuple[int, int, int], Tuple[int, int, int]], vtables: Dict[str, Any]) -> None:
        """Update fixed-address RoPE/mask/meta DRAM tables ONLY when camera resolution changes (zero recapture!)."""
        import ttnn

        key = (grid_thw[0][1], grid_thw[0][2], grid_thw[1][1], grid_thw[1][2])
        if key == self._last_res_key:
            return
        put = ttnn.copy_host_to_device_tensor
        put(ttnn.from_torch(vtables["rope_packed"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.rope)
        put(ttnn.from_torch(vtables["win_masks_packed"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.win_masks)
        put(ttnn.from_torch(vtables["full_masks_packed"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.full_masks)
        put(ttnn.from_torch(vtables["att_meta_i32"], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.att_meta)
        self._last_res_key = key

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> List[int]:
        lin = y * self.ncol + x
        wf = self._noc[(x, 9)]
        hub = self._noc[(self.ncol - 1, 9)]
        g = self._rect((0, 0), (self.ncol - 1, 9))
        return [
            x, y, lin,
            wf[0], wf[1], hub[0], hub[1],
            self._noc[(x, 0)][0],
            self._noc[(0, 0)][0],
            self._noc[(self.ncol - 1, 0)][0],
            g[0], g[1], g[2], g[3],
            *[self._noc[(x, yy)][1] for yy in range(10)],
        ]

    def _common_args(self, pix_in) -> List[int]:
        addr = lambda t: int(t.buffer_address())
        return [
            addr(pix_in),
            addr(self.qkv),
            addr(self.ctx),
            addr(self.lnq_out),
            addr(self.merg_in),
            addr(self.merg_h),
            addr(self.m2_tile),
            addr(self.img_out),
            addr(self.rope),
            addr(self.win_masks),
            addr(self.full_masks),
            addr(self.att_meta),
            addr(self.gam),
            addr(self.bvec),
            addr(self.consts),
            addr(self.wpatch),
            addr(self.wmerg),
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
        cbs = []
        for idx in (CB_IN08, CB_W8, CB_O8):
            cbs.append(cbd(T8, idx, bfp8, T8))
        for idx in (CB_IN0, CB_W16, CB_BIAS, CB_O16, CB_QKV_R, CB_G_TMP, CB_Q8, CB_KV8, CB_SS, CB_M, CB_OP):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_STAT, CB_R, CB_SCR, CB_PL, CB_OACC):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.extend(
            [
                cbd(MSK_TOTAL * T16, CB_MSK, bf16, T16),
                cbd(4 * T16, CB_CONST, bf16, T16),
                cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
                cbd(16 * T32, CB_XRES, fp32, T32),
                cbd(20 * T16, CB_ROPE, bf16, T16),
                cbd(GAM_BYTES, CB_GAM, bf16, GAM_BYTES),
                cbd(40 * T16, CB_HOWN, bf16, T16),
                cbd(META_BYTES, CB_META, bf16, META_BYTES),
                cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES),
            ]
        )
        return cbs

    def program(self, pix_in):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            f32_bits(C.V_NORM_EPS),
            f32_bits(1.0 / float(C.V_HIDDEN)),
            self.off_o,
            self.off_gu,
            self.off_down,
            self.off_m2,
            *self.west_banks,
            *self.east_banks,
            *ttnn.TensorAccessorArgs(self.qkv).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(self.img_out).get_compile_time_args(),
        ]
        common = self._common_args(pix_in)
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [x, y]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_XRES, CB_SCR, CB_PL):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        defines = [
            ("EO1_NCOL", str(self.ncol)),
            ("EO1_EAST_X", str(self.east_x)),
            ("EO1_MM_FID", str(self.preset.mm_fidelity)),
            ("EO1_ATT_FID", str(self.preset.att_fidelity)),
        ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=EV_KERNELS["ncrisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=EV_KERNELS["brisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=EV_KERNELS["trisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt_t,
                common_runtime_args=[],
                config=cc,
            ),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=cores, initial_value=0),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._cb_descriptors())

    def io_tensors(self, pix_in) -> List[Any]:
        return [
            pix_in,
            self.qkv,
            self.ctx,
            self.lnq_out,
            self.merg_in,
            self.merg_h,
            self.m2_tile,
            self.img_out,
            self.rope,
            self.win_masks,
            self.full_masks,
            self.att_meta,
            self.gam,
            self.bvec,
            self.consts,
            self.wpatch,
            self.wmerg,
            *self.wv,
        ]

    def run(self, pix_in) -> Any:
        import ttnn

        ttnn.generic_op(self.io_tensors(pix_in), self.program(pix_in))
        return self.img_out
