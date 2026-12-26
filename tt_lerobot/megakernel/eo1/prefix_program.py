"""Stage 2 (``EO1_PREFIX``) host driver & SHARED 36L Qwen2.5-VL-3B 8-bank bfp8 backbone weights on device."""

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
EP_KERNELS = {r: str(KDIR / f"ep_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match ep_defs.hpp (28 CBs: 0..27)
CB_IN0, CB_IN08, CB_W8, CB_BIAS, CB_TD = 0, 1, 2, 3, 4
CB_O16, CB_O8, CB_STAT, CB_R, CB_SCR = 5, 6, 7, 8, 9
CB_QKV_R, CB_K_ROT, CB_Q, CB_K, CB_V = 10, 11, 12, 13, 14
CB_SS, CB_M, CB_PL, CB_OP, CB_OACC, CB_EMB_IN = 15, 16, 17, 18, 19, 20
CB_CONST, CB_SYNC, CB_XRES, CB_ROPE, CB_GAM, CB_HOWN, CB_ARENA = 21, 22, 23, 24, 25, 26, 27

T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 1_015_808
SYNC_BYTES = 64 * 16
GAM_BYTES = (2 * C.L_DEPTH) * 8 * 64  # 72 * 512 = 36,864 B


def make_lm_constants_tensor(device) -> Any:
    """5 bf16 constant tiles: [ONES, IDENT, ZERO, CAUSAL, RMASK16 (rows 0..15 = 1.0, 16..31 = 0.0)].

    Shared by Stage 2 (uses 0..3) and Stage 3 (uses 0..4)!
    """
    import ttnn

    ri = torch.arange(TILE)[:, None]
    cj = torch.arange(TILE)[None, :]
    causal = torch.where(cj <= ri, 0.0, -1e4)
    rmask16 = torch.zeros(TILE, TILE, dtype=torch.float32)
    rmask16[: C.CHUNK_SIZE, :] = 1.0
    t = torch.cat(
        [torch.ones(TILE, TILE), torch.eye(TILE), torch.zeros(TILE, TILE), causal, rmask16], dim=1
    ).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 5 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _gu4_col(q: int, t: int) -> int:
    """Quad q -> [up(2q), gate(2q), up(2q+1), gate(2q+1)] inside w_gu = [up(352) | gate(352)]."""
    p = 2 * q + (t >> 1)
    return p + C.L_I * (t & 1)


def _pack_lm_gammas(weights: EO1FoldedWeights) -> torch.Tensor:
    """Pack 73 RMSNorm vectors (36 * [ln1, ln2] + final_norm) -> [73 * 64, 32] bf16 RM (64B pages).

    Shared by Stage 2 (reads 0..70) and Stage 3 (reads 0..72)!
    """
    rows: List[torch.Tensor] = []
    for lay in weights.layers:
        rows.append(lay.ln1_w.reshape(C.L_D, TILE))
        rows.append(lay.ln2_w.reshape(C.L_D, TILE))
    rows.append(weights.final_norm_w.reshape(C.L_D, TILE))
    return torch.cat(rows, dim=0).to(torch.bfloat16).contiguous()


def _pack_lm_biases(weights: EO1FoldedWeights) -> torch.Tensor:
    """Pack compact 64B Q/V biases across all 36 layers -> [36 * 72, 32] bf16 RM.

    Shared by Stage 2 and Stage 3!
    """
    rows: List[torch.Tensor] = []
    for lay in weights.layers:
        rows.append(lay.b_q.reshape(C.L_NQ, TILE))    # 64
        rows.append(lay.b_v.reshape(C.L_NKV, TILE))   # 8
    out = torch.cat(rows, dim=0).to(torch.bfloat16).contiguous()
    assert out.shape == (C.L_DEPTH * 72, TILE), out.shape
    return out


class EO1BackboneWeightsOnDevice:
    """SHARED 36L Qwen2.5-VL-3B 8-bank bfp8 arenas (3.01 GB) & bf16 K_ALL/V_ALL caches for Stage 2 AND Stage 3!

    Uses exact 50/50 West/East DRAM-half splitting -> 150.00 pages/bank on ALL 8 Blackhole DRAM banks!
    """

    def __init__(
        self,
        device,
        weights: EO1FoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        ncol: int = 11,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_pt = int(max_pt)
        self.ncol = int(ncol)
        self.east_x, self.west_banks, self.east_banks = discover_dram_halves(device, ncol=self.ncol)
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.embed = registry.register(
            "lm/embed",
            ttnn.from_torch(
                weights.embed_tokens.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # 36 shared 8-bank bfp8 layer arenas [QKV | O | GU | DOWN] (exact 50/50 West/East -> 150.00 pages/bank!)
        self.wl: List[Any] = []
        offs_bytes: List[int] = []
        for l, lay in enumerate(weights.layers):
            arena, offs = pack_we_banklocal_8bank_arena(
                [
                    (lay.w_qkv, C.L_NQKV_Q, 16, 4, None),   # 20 quads, ct=4, pc=16, nq=4 -> 64 tiles/page
                    (lay.w_o, C.L_DP, 32, 2, None),         # 32 pairs, ct=2, pc=32, nq=2 -> 64 tiles/page
                    (lay.w_gu, C.L_GU_Q, 16, 4, _gu4_col),  # 176 quads, ct=4, pc=16, nq=4 -> 64 tiles/page
                    (lay.w_down, C.L_DP, 32, 2, None),      # 32 pairs, ct=2, pc=32, nq=11 -> 64 tiles/page
                ],
                ncol=self.ncol,
                east_x=self.east_x,
                west_banks=self.west_banks,
                east_banks=self.east_banks,
                dtype=torch.bfloat16,
                exact_half=True,
            )
            if l == 0:
                offs_bytes = [offs[1] * T8, offs[2] * T8, offs[3] * T8]
            self.wl.append(
                registry.register(f"lm/wl_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
            )
        self.off_o, self.off_gu, self.off_down = offs_bytes

        self.gam = registry.register(
            "lm/gam",
            ttnn.from_torch(
                _pack_lm_gammas(weights),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.bvec = registry.register(
            "lm/bvec",
            ttnn.from_torch(
                _pack_lm_biases(weights),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = registry.register("lm/consts", make_lm_constants_tensor(device))
        self.state_emb = registry.register(
            "lm/state_emb",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, C.L_HIDDEN]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, dram
            ),
        )

        # Shared Stage 2 scratch & compact 36L bf16 K_ALL / V_ALL caches (only 9.4 MB each at max_pt=16!)
        def alloc(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        rows = self.max_pt * TILE
        self.q_v = alloc("lm/q_v", [C.L_HQ * rows, C.L_HD_RAW], ttnn.bfloat16)
        self.ctx_v = alloc("lm/ctx_v", [rows, C.L_HIDDEN], ttnn.bfloat16)
        self.k_all = alloc("lm/k_all", [C.L_DEPTH * C.L_HKV * rows, C.L_HD_RAW], ttnn.bfloat16)
        self.v_all = alloc("lm/v_all", [C.L_DEPTH * C.L_HKV * rows, C.L_HD_RAW], ttnn.bfloat16)

    def upload_state_emb(self, state_emb_1_2048: torch.Tensor) -> None:
        """Upload projected proprioceptive state ``[1, 2048]`` bf16 into fixed-address DRAM (ZERO recapture!)."""
        import ttnn

        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                state_emb_1_2048.to(torch.bfloat16).reshape(1, C.L_HIDDEN).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            ),
            self.state_emb,
        )


class EO1PrefixProgram:
    """Persistent Stage 2 (``EO1_PREFIX``) program for one compiled prompt bucket (256, 384, or 512)."""

    def __init__(
        self,
        device,
        shared: EO1BackboneWeightsOnDevice,
        preset: C.EO1CompiledPreset,
        registry: PersistentBufferRegistry,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        assert self.ncol == shared.ncol
        self.pt = preset.pt
        self.nb = preset.nb_lm
        self.rpb = preset.rpb_lm
        self.bucket = preset.prefix_len
        dram = ttnn.DRAM_MEMORY_CONFIG

        # Fixed-address per-bucket runtime RoPE & D_l k_bias tables (updated when prefix_len/res changes!)
        self.rope = registry.register(
            f"ep/b{self.bucket}/rope",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.pt * 8 * TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
            ),
        )
        self.ktab = registry.register(
            f"ep/b{self.bucket}/ktab",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.L_DEPTH * C.L_HKV * self.pt * C.L_HD * TILE, TILE]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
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
        wf = self._noc[(x, 9)]
        hub = self._noc[(self.ncol - 1, 9)]
        g = self._rect((0, 0), (self.ncol - 1, 9))
        kv_g = (y >> 2) if y < 8 else 0
        kvr = self._rect((0, 4 * kv_g), (self.ncol - 1, 4 * kv_g + 3))
        return [
            x, y, y * self.ncol + x,
            wf[0], wf[1], hub[0], hub[1],
            self._noc[(x, 0)][0],
            self._noc[(0, 0)][0],
            self._noc[(self.ncol - 1, 0)][0],
            g[0], g[1], g[2], g[3],
            *[self._noc[(x, yy)][1] for yy in range(10)],
            kvr[0], kvr[1], kvr[2], kvr[3],
        ]

    def _common_args(self, img_out, tokens) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(tokens),
            addr(sh.embed),
            addr(img_out),
            addr(sh.state_emb),
            addr(sh.q_v),
            addr(sh.ctx_v),
            addr(sh.k_all),
            addr(sh.v_all),
            addr(self.rope),
            addr(self.ktab),
            addr(sh.gam),
            addr(sh.bvec),
            addr(sh.consts),
            *[addr(t) for t in sh.wl],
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
        for idx in (CB_IN0, CB_BIAS, CB_TD, CB_O16, CB_QKV_R, CB_K_ROT, CB_Q, CB_K, CB_V, CB_SS, CB_M, CB_OP, CB_EMB_IN):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_STAT, CB_R, CB_SCR, CB_PL, CB_OACC):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.extend(
            [
                cbd(4 * T16, CB_CONST, bf16, T16),
                cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
                cbd(16 * T32, CB_XRES, fp32, T32),
                cbd(16 * T16, CB_ROPE, bf16, T16),
                cbd(GAM_BYTES, CB_GAM, bf16, GAM_BYTES),
                cbd(self.rpb * 36 * T16, CB_HOWN, bf16, T16),
                cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES),
            ]
        )
        return cbs

    def program(self, img_out, tokens):
        import ttnn

        sh = self.shared
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            sh.max_pt,
            self.nb,
            self.rpb,
            f32_bits(C.L_NORM_EPS),
            f32_bits(1.0 / float(C.L_HIDDEN)),
            sh.off_o,
            sh.off_gu,
            sh.off_down,
            *sh.west_banks,
            *sh.east_banks,
            *ttnn.TensorAccessorArgs(sh.k_all).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(sh.embed).get_compile_time_args(),
        ]
        common = self._common_args(img_out, tokens)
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
            ("EO1_EAST_X", str(sh.east_x)),
            ("EO1_MM_FID", str(self.preset.mm_fidelity)),
            ("EO1_ATT_FID", str(self.preset.att_fidelity)),
        ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=EP_KERNELS["ncrisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=EP_KERNELS["brisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=EP_KERNELS["trisc"],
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

    def io_tensors(self, img_out, tokens) -> List[Any]:
        sh = self.shared
        return [
            tokens,
            sh.embed,
            img_out,
            sh.state_emb,
            sh.q_v,
            sh.ctx_v,
            sh.k_all,
            sh.v_all,
            self.rope,
            self.ktab,
            sh.gam,
            sh.bvec,
            sh.consts,
            *sh.wl,
        ]

    def run(self, img_out, tokens) -> Tuple[Any, Any]:
        import ttnn

        ttnn.generic_op(self.io_tensors(img_out, tokens), self.program(img_out, tokens))
        return self.shared.k_all, self.shared.v_all
