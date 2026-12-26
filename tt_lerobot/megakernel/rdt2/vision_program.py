"""Stage 1 (``RDT2_VISION``) host driver: PatchEmbed + 32L Qwen2.5-VL ViT + 2x2 Merger persistent megakernel."""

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
    RDT2FoldedWeights,
    discover_dram_halves,
    pack_we_banklocal_8bank_arena,
)

KDIR = Path(__file__).resolve().parent / "kernels"
RV_KERNELS = {r: str(KDIR / f"rv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match rv_defs.hpp (27 CBs: 0..26)
CB_IN0, CB_IN08, CB_W8, CB_W16, CB_BIAS = 0, 1, 2, 3, 4
CB_O16, CB_O8, CB_STAT, CB_R, CB_SCR = 5, 6, 7, 8, 9
CB_QKV_R, CB_G_TMP, CB_Q8, CB_KV8, CB_MSK = 10, 11, 12, 13, 14
CB_SS, CB_M, CB_PL, CB_OP, CB_OACC = 15, 16, 17, 18, 19
CB_CONST, CB_SYNC, CB_XRES, CB_ROPE, CB_GAM, CB_HOWN, CB_ARENA = 20, 21, 22, 23, 24, 25, 26

T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 921_600
SYNC_BYTES = 64 * 16
GAM_BYTES = (2 * C.V_DEPTH + 1) * 4 * 64  # 65 * 256 = 16,640 B


def make_vision_constants_tensor(device) -> Any:
    """5 bf16 constant tiles: [ONES, IDENT, ZERO, ROPE_P, FMASK (cols 0..23 = 0, cols 24..31 = -1e4)]."""
    import ttnn

    vgeom = C.build_vision_geometry()
    fmask = torch.full((TILE, TILE), -1e4, dtype=torch.float32)
    fmask[:, :24] = 0.0  # 1512 = 47 * 32 + 24
    t = torch.cat(
        [
            torch.ones(TILE, TILE),
            torch.eye(TILE),
            torch.zeros(TILE, TILE),
            vgeom["p_rope"],
            fmask,
        ],
        dim=1,
    ).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 5 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _gu2_col(p: int, t: int) -> int:
    """Interleaved ct=2 GU pair p -> [up(p), gate(p)] inside w_gu = [gate(110)|up(110)]."""
    return p + C.V_I * (1 - t)


def _pack_vision_rope_bf16() -> torch.Tensor:
    """Pack [48, 5, 32, 32] bf16 RoPE tiles: [cos_ab, -sin_ab, +sin_ab, cos_c, sin_c_signed]."""
    cs = C.build_vision_geometry()["rope_cs"]  # [48, 4, 32, 32] fp32
    cos_ab = cs[:, 0]
    sin_ab = cs[:, 1]
    cos_c = cs[:, 2]
    sin_c_s = cs[:, 3]
    stacked = torch.stack([cos_ab, -sin_ab, sin_ab, cos_c, sin_c_s], dim=1)  # [48, 5, 32, 32]
    return stacked.reshape(C.V_M * 5 * TILE, TILE).to(torch.bfloat16).contiguous()


def _pack_vision_gammas(weights: RDT2FoldedWeights) -> torch.Tensor:
    """Pack 65 RMSNorm vectors (32 * [norm1, norm2] + merger.ln_q) -> [65 * 40, 32] bf16 RM (64B pages)."""
    rows: List[torch.Tensor] = []
    for blk in weights.vis_blocks:
        rows.append(blk.norm1_w.reshape(C.V_D, TILE))
        rows.append(blk.norm2_w.reshape(C.V_D, TILE))
    rows.append(weights.merger_ln_q.reshape(C.V_D, TILE))
    return torch.cat(rows, dim=0).to(torch.bfloat16).contiguous()  # [2600, 32]


def _pack_vision_biases(weights: RDT2FoldedWeights) -> torch.Tensor:
    """Pack compact 64B bias vectors -> [14520, 32] bf16 RM matching rv_defs.hpp BV_* offsets."""
    rows: List[torch.Tensor] = []
    for blk in weights.vis_blocks:
        rows.extend(
            [
                blk.b_qkv.reshape(C.V_NQKV, TILE),    # 144
                blk.b_proj.reshape(C.V_D, TILE),      # 40
                blk.b_gate.reshape(C.V_I, TILE),      # 110
                blk.b_up.reshape(C.V_I, TILE),        # 110
                blk.b_down.reshape(C.V_D, TILE),      # 40
            ]
        )
    rows.extend(
        [
            weights.pe_b.to(torch.bfloat16).reshape(C.V_D, TILE),      # 40
            weights.merger_m0_b.reshape(C.V_MERG_D, TILE),             # 160
            weights.merger_m2_b.reshape(C.V_OUT_D, TILE),              # 112
        ]
    )
    out = torch.cat(rows, dim=0).to(torch.bfloat16).contiguous()
    assert out.shape == (32 * 444 + 40 + 160 + 112, TILE), out.shape
    return out


class RDT2VisionProgram:
    """Persistent Stage 1 (``RDT2_VISION``) megakernel: PatchEmbed + 32L Qwen2.5-VL ViT + 2x2 Merger."""

    def __init__(
        self,
        device,
        weights: RDT2FoldedWeights,
        preset: C.RDT2CompiledPreset,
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
            "rv/wpatch", upload_bank_striped_arena(device, pe_arena, dtype=ttnn.bfloat16)
        )

        # 2. 32 per-block 8-bank bfp8 arenas [QKV(pc=40) | O(pc=48) | GU(ct=4,pc=20) | DOWN(pc=55)]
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
                registry.register(f"rv/wv_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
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
            "rv/wmerg", upload_bank_striped_arena(device, m_arena, dtype=ttnn.bfloat8_b)
        )

        # 4. Static tables: constants, RoPE, window masks, compact gammas, compact biases
        self.consts = registry.register("rv/consts", make_vision_constants_tensor(device))
        self.rope = registry.register(
            "rv/rope",
            ttnn.from_torch(
                _pack_vision_rope_bf16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        vgeom = C.build_vision_geometry()
        wm = vgeom["win_masks"]  # [N_mask, 32, 32]
        self.win_masks = registry.register(
            "rv/win_masks",
            ttnn.from_torch(
                wm.reshape(-1, TILE).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.gam = registry.register(
            "rv/gam",
            ttnn.from_torch(
                _pack_vision_gammas(weights),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.bvec = registry.register(
            "rv/bvec",
            ttnn.from_torch(
                _pack_vision_biases(weights),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # 5. Persistent DRAM scratch & output buffers (registered BEFORE seal!)
        def alloc(name: str, shape: List[int], dtype, layout=ttnn.TILE_LAYOUT):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, dram),
            )

        self.qkv = alloc("rv/qkv", [3 * C.V_HEADS * C.V_M * TILE, C.V_HD * TILE], ttnn.bfloat8_b)
        self.ctx = alloc("rv/ctx", [C.V_M * TILE, C.V_DCTX * TILE], ttnn.bfloat8_b)
        self.lnq_out = alloc("rv/lnq_out", [C.V_M * TILE, C.V_HIDDEN], ttnn.bfloat16)
        self.merg_in = alloc("rv/merg_in", [C.V_M_MERG * TILE, C.V_MERG_IN], ttnn.bfloat16)
        self.merg_h = alloc("rv/merg_h", [C.V_M_MERG * TILE, C.V_MERG_IN], ttnn.bfloat16)
        self.m2_tile = alloc("rv/m2_tile", [C.V_M_MERG * TILE, C.V_OUT_HIDDEN], ttnn.bfloat16)
        self.img_out = alloc("rv/img_out", [C.V_M_MERG * TILE, C.V_OUT_HIDDEN], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)

        # Precompute per-core window attention spans
        self._q_spans = vgeom["q_spans"]
        self._q_mask_base = vgeom["q_mask_base"]

        # Cache worker NoC coordinates
        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _attn_meta(self, lin: int) -> Tuple[int, int, List[int]]:
        if lin >= 96:
            return 0, 0, [0] * 8
        grp = lin % 6
        q0 = grp * 8
        wk0 = min(self._q_spans[q0 + rq][0] for rq in range(8))
        wk1 = max(self._q_spans[q0 + rq][1] for rq in range(8))
        qsp = []
        for rq in range(8):
            k0, k1 = self._q_spans[q0 + rq]
            mb = self._q_mask_base[q0 + rq]
            qsp.append((k0 & 0xFF) | ((k1 & 0xFF) << 8) | ((mb & 0xFFFF) << 16))
        return wk0, wk1, qsp

    def _core_args(self, x: int, y: int) -> List[int]:
        lin = y * self.ncol + x
        wf = self._noc[(x, 9)]
        hub = self._noc[(self.ncol - 1, 9)]
        g = self._rect((0, 0), (self.ncol - 1, 9))
        wk0, wk1, qsp = self._attn_meta(lin)
        return [
            x, y, lin,
            wf[0], wf[1], hub[0], hub[1],
            self._noc[(x, 0)][0],
            self._noc[(0, 0)][0],
            self._noc[(self.ncol - 1, 0)][0],
            g[0], g[1], g[2], g[3],
            *[self._noc[(x, yy)][1] for yy in range(10)],
            wk0, wk1, *qsp,
        ]

    def _trisc_args(self, x: int, y: int) -> List[int]:
        lin = y * self.ncol + x
        wk0, wk1, qsp = self._attn_meta(lin)
        return [x, y, wk0, wk1, *qsp]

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
        # Dynamic re-pointed CBs (minimal 1-page descriptors; CB_MSK is permanent static 32-tile!)
        for idx in (CB_IN08, CB_W8, CB_O8, CB_Q8, CB_KV8):
            cbs.append(cbd(T8, idx, bfp8, T8))
        for idx in (CB_IN0, CB_W16, CB_BIAS, CB_O16, CB_QKV_R, CB_G_TMP, CB_SS, CB_M, CB_OP):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_STAT, CB_R, CB_SCR, CB_PL, CB_OACC):
            cbs.append(cbd(T32, idx, fp32, T32))
        # Static permanent CBs (including permanent L1-cached 32-tile CB_WMSK = 64 KiB -> ZERO DRAM mask reads!)
        cbs.extend(
            [
                cbd(32 * T16, CB_MSK, bf16, T16),
                cbd(5 * T16, CB_CONST, bf16, T16),
                cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
                cbd(24 * T32, CB_XRES, fp32, T32),
                cbd(30 * T16, CB_ROPE, bf16, T16),
                cbd(GAM_BYTES, CB_GAM, bf16, GAM_BYTES),
                cbd(60 * T8, CB_HOWN, bfp8, T8),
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
                rt_t[x][y] = self._trisc_args(x, y)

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
            ("RDT2_NCOL", str(self.ncol)),
            ("RDT2_EAST_X", str(self.east_x)),
            ("RDT2_MM_FID", str(self.preset.mm_fidelity)),
            ("RDT2_ATT_FID", str(self.preset.att_fidelity)),
        ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=RV_KERNELS["ncrisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=RV_KERNELS["brisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=RV_KERNELS["trisc"],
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
