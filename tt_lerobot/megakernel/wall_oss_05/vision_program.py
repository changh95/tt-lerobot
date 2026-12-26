"""Stage 1 (``W05_VISION``) host driver: Folded PatchEmbed + 32L Qwen2.5-VL-3B ViT + 2x2 Merger persistent megakernel."""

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
    WallOSS05FoldedWeights,
    discover_dram_halves,
    pack_we_banklocal_8bank_arena,
    split_we,
)

KDIR = Path(__file__).resolve().parent / "kernels"
WV_KERNELS = {r: str(KDIR / f"wv_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match wv_defs.hpp (26 CBs: 0..25)
CB_IN0, CB_IN08, CB_W8, CB_W16, CB_BIAS = 0, 1, 2, 3, 4
CB_O16, CB_O8, CB_STAT, CB_R, CB_SCR = 5, 6, 7, 8, 9
CB_QKV_R, CB_G_TMP, CB_Q8, CB_KV8 = 10, 11, 12, 13
CB_SS, CB_M, CB_PL, CB_OP, CB_OACC = 14, 15, 16, 17, 18
CB_CONST, CB_SYNC, CB_XRES, CB_ROPE, CB_GAM, CB_HOWN, CB_ARENA = 19, 20, 21, 22, 23, 24, 25

T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 921_600
SYNC_BYTES = 64 * 16
GAM_BYTES = (2 * C.V_DEPTH + 1) * 4 * 64  # 65 * 256 = 16,640 B


def make_vision_constants_tensor(device) -> Any:
    """4 bf16 constant tiles: [ONES, IDENT, ZERO, ROPE_P] (ZERO attention mask tiles needed!)."""
    import ttnn

    vgeom = C.build_vision_geometry()
    t = torch.cat(
        [
            torch.ones(TILE, TILE),
            torch.eye(TILE),
            torch.zeros(TILE, TILE),
            vgeom["p_rope"],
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
    """Interleaved ct=2 GU pair p -> [up(p), gate(p)] inside w_gu = [gate(110) | up(110)]."""
    return p + C.V_I * (1 - t)


def _pack_vision_rope_bf16() -> torch.Tensor:
    """Pack [32, 5, 32, 32] bf16 single-camera RoPE tiles (cam 0 and cam 1 share identical 2D RoPE!)."""
    r5 = C.build_vision_geometry()["rope_5"]  # [32, 5, 32, 32] fp32
    return r5.reshape(C.V_M_CAM * 5 * TILE, TILE).to(torch.bfloat16).contiguous()


def _pack_vision_gammas(weights: WallOSS05FoldedWeights) -> torch.Tensor:
    """Pack 65 RMSNorm vectors (32 * [norm1, norm2] + merger.ln_q) -> [65 * 40, 32] bf16 RM (64B pages)."""
    rows: List[torch.Tensor] = []
    for blk in weights.vis_blocks:
        rows.append(blk.norm1_w.reshape(C.V_D, TILE))
        rows.append(blk.norm2_w.reshape(C.V_D, TILE))
    rows.append(weights.merger_ln_q.reshape(C.V_D, TILE))
    return torch.cat(rows, dim=0).to(torch.bfloat16).contiguous()


def _pack_vision_biases(weights: WallOSS05FoldedWeights, ncol: int, east_x: int) -> torch.Tensor:
    """Pack contiguous per-(layer, col) 44-vector (2,816 B) bias rows -> [(32 + 1) * ncol, 44 * 32] bf16 RM.

    Eliminates 43 tiny 64B DRAM reads/layer/core -> 1 single contiguous 2,816B read/layer!
    Layout per block row (l * ncol + x):
      [0..14]  b_qkv[u0*3 .. (u0+nu)*3 - 1]
      [15..18] b_proj[c0 .. c0+n_d - 1]
      [19..38] interleaved [b_up[p], b_gate[p]] for p in p0..p0+pn-1
      [39..42] b_down[c0 .. c0+n_d - 1]
    Layout per extra row (32 * ncol + x):
      [0..3]   pe_b[c0 .. c0+n_d - 1]
      [4..19]  merger_m0_b[q0*4 .. (q0+nq0)*4 - 1]
      [20..27] merger_m2_b[q0*4 .. (q0+nq2)*4 - 1]
    """
    BV_ROW_VECS = 44
    out = torch.zeros((C.V_DEPTH + 1) * ncol, BV_ROW_VECS, TILE, dtype=torch.bfloat16)
    pe_b = weights.pe_b.to(torch.bfloat16).reshape(C.V_D, TILE)
    m0_b = weights.merger_m0_b.reshape(C.V_MERG_D, TILE)
    m2_b = weights.merger_m2_b.reshape(C.V_OUT_D, TILE)

    for x in range(ncol):
        u0, nu = split_we(3 * C.V_HEADS, x, ncol, east_x)
        c0, n_d = split_we(C.V_D, x, ncol, east_x)
        p0, pn = split_we(C.V_I, x, ncol, east_x)
        q0_m0, nq_m0 = split_we(C.V_MERG_D // 4, x, ncol, east_x)
        q0_m2, nq_m2 = split_we(C.V_OUT_D // 4, x, ncol, east_x)
        assert nu * C.V_HD <= 15 and n_d <= 4 and 2 * pn <= 20 and nq_m0 * 4 <= 16 and nq_m2 * 4 <= 8

        for l, blk in enumerate(weights.vis_blocks):
            r = out[l * ncol + x]
            bqkv = blk.b_qkv.reshape(C.V_NQKV, TILE)
            bproj = blk.b_proj.reshape(C.V_D, TILE)
            bup = blk.b_up.reshape(C.V_I, TILE)
            bgate = blk.b_gate.reshape(C.V_I, TILE)
            bdown = blk.b_down.reshape(C.V_D, TILE)
            r[0 : nu * C.V_HD] = bqkv[u0 * C.V_HD : (u0 + nu) * C.V_HD]
            r[15 : 15 + n_d] = bproj[c0 : c0 + n_d]
            for pi in range(pn):
                r[19 + 2 * pi + 0] = bup[p0 + pi]
                r[19 + 2 * pi + 1] = bgate[p0 + pi]
            r[39 : 39 + n_d] = bdown[c0 : c0 + n_d]

        re = out[C.V_DEPTH * ncol + x]
        re[0:n_d] = pe_b[c0 : c0 + n_d]
        re[4 : 4 + nq_m0 * 4] = m0_b[q0_m0 * 4 : (q0_m0 + nq_m0) * 4]
        re[20 : 20 + nq_m2 * 4] = m2_b[q0_m2 * 4 : (q0_m2 + nq_m2) * 4]

    return out.reshape((C.V_DEPTH + 1) * ncol, BV_ROW_VECS * TILE).contiguous()


class WallOSS05VisionProgram:
    """Persistent Stage 1 (``W05_VISION``) megakernel: PatchEmbed + 32L Qwen2.5-VL-3B ViT + 2x2 Merger."""

    def __init__(
        self,
        device,
        weights: WallOSS05FoldedWeights,
        preset: C.WallOSS05CompiledPreset,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        self.preset = preset
        self.ncol = preset.grid_x
        self.east_x, self.west_banks, self.east_banks = discover_dram_halves(device, ncol=self.ncol)
        dram = ttnn.DRAM_MEMORY_CONFIG

        k0_tiles = split_we(C.V_I, 5, self.ncol, self.east_x)[0]
        k1_tiles = C.V_I - k0_tiles
        k0_rows = k0_tiles * TILE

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
            "wv/wpatch", upload_bank_striped_arena(device, pe_arena, dtype=ttnn.bfloat16)
        )

        # 2. 32 per-block 8-bank bfp8 arenas [QKV(pc=40) | O(pc=48) | GU(ct=2,pc=40) | DOWN0(pc=K0) | DOWN1(pc=K1)]
        self.wv: List[Any] = []
        block_offs: List[int] = []
        for l, blk in enumerate(weights.vis_blocks):
            arena, offs = pack_we_banklocal_8bank_arena(
                [
                    (blk.w_qkv, 3 * C.V_HEADS, 40, 1, None),
                    (blk.w_proj, C.V_D, 48, 1, None),
                    (blk.w_gu, C.V_I, 40, 2, _gu2_col),
                    (blk.w_down[:k0_rows, :], C.V_D, k0_tiles, 1, None),
                    (blk.w_down[k0_rows:, :], C.V_D, k1_tiles, 1, None),
                ],
                ncol=self.ncol,
                east_x=self.east_x,
                west_banks=self.west_banks,
                east_banks=self.east_banks,
                dtype=torch.bfloat16,
                subs=[C.V_HD, 1, 1, 1, 1],
            )
            if l == 0:
                block_offs = [o * T8 for o in offs]
            self.wv.append(
                registry.register(f"wv/wv_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
            )
        self.off_o, self.off_gu, self.off_down0, self.off_down1 = (
            block_offs[1], block_offs[2], block_offs[3], block_offs[4]
        )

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
            "wv/wmerg", upload_bank_striped_arena(device, m_arena, dtype=ttnn.bfloat8_b)
        )

        # 4. Static tables: constants, RoPE, compact gammas, compact biases
        self.consts = registry.register("wv/consts", make_vision_constants_tensor(device))
        self.rope = registry.register(
            "wv/rope",
            ttnn.from_torch(
                _pack_vision_rope_bf16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.gam = registry.register(
            "wv/gam",
            ttnn.from_torch(
                _pack_vision_gammas(weights),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.bvec = registry.register(
            "wv/bvec",
            ttnn.from_torch(
                _pack_vision_biases(weights, self.ncol, self.east_x),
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

        self.qkv = alloc("wv/qkv", [3 * C.V_HEADS * C.V_M * TILE, C.V_HD * TILE], ttnn.bfloat8_b)
        self.ctx = alloc("wv/ctx", [C.V_M * TILE, C.V_DCTX * TILE], ttnn.bfloat8_b)
        self.lnq_out = alloc("wv/lnq_out", [C.V_M * TILE, C.V_HIDDEN], ttnn.bfloat16)
        self.merg_in = alloc("wv/merg_in", [C.V_M_MERG * TILE, C.V_MERG_IN], ttnn.bfloat16)
        self.merg_h = alloc("wv/merg_h", [C.V_M_MERG * TILE, C.V_MERG_IN], ttnn.bfloat16)
        self.m2_tile = alloc("wv/m2_tile", [C.V_M_MERG * TILE, C.V_OUT_HIDDEN], ttnn.bfloat16)
        self.img_out = alloc("wv/img_out", [C.V_M_MERG * TILE, C.V_OUT_HIDDEN], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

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
        for idx in (CB_IN08, CB_W8, CB_O8, CB_Q8, CB_KV8):
            cbs.append(cbd(T8, idx, bfp8, T8))
        for idx in (CB_IN0, CB_W16, CB_BIAS, CB_O16, CB_QKV_R, CB_G_TMP, CB_SS, CB_M, CB_OP):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_STAT, CB_R, CB_SCR, CB_PL, CB_OACC):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.extend(
            [
                cbd(4 * T16, CB_CONST, bf16, T16),
                cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
                cbd(32 * T32, CB_XRES, fp32, T32),
                cbd(40 * T16, CB_ROPE, bf16, T16),
                cbd(GAM_BYTES, CB_GAM, bf16, GAM_BYTES),
                cbd(80 * T8, CB_HOWN, bfp8, T8),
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
            self.off_down0,
            self.off_down1,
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
            ("W05_NCOL", str(self.ncol)),
            ("W05_EAST_X", str(self.east_x)),
            ("W05_MM_FID", str(self.preset.mm_fidelity)),
            ("W05_ATT_FID", str(self.preset.att_fidelity)),
        ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=WV_KERNELS["ncrisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=WV_KERNELS["brisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=WV_KERNELS["trisc"],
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
