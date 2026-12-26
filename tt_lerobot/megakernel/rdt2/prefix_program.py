"""Stage 2 (``RDT2_PREFIX``) host driver: shared 13L+L13KV Qwen2.5-VL-7B 8-bank bfp8 arenas + per-bucket program."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from tt_lerobot.megakernel.common import (
    N_DRAM_BANKS,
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
    pack_we_banklocal_8bank_arena_kouter,
)

KDIR = Path(__file__).resolve().parent / "kernels"
RP_KERNELS = {r: str(KDIR / f"rp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match rp_defs.hpp (28 CBs: 0..27)
CB_IN0, CB_IN08, CB_W8, CB_BIAS, CB_TD = 0, 1, 2, 3, 4
CB_O16, CB_O8, CB_STAT, CB_R, CB_SCR = 5, 6, 7, 8, 9
CB_QKV_R, CB_K_ROT, CB_Q, CB_KS, CB_V8 = 10, 11, 12, 13, 14
CB_SS, CB_M, CB_PL, CB_OP, CB_OACC, CB_EMB_IN = 15, 16, 17, 18, 19, 20
CB_CONST, CB_SYNC, CB_XRES, CB_ROPE, CB_GAM, CB_HOWN, CB_ARENA = 21, 22, 23, 24, 25, 26, 27

T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 983_040
SYNC_BYTES = 64 * 16
GAM_BYTES = (2 * C.L_FULL_LAYERS + 1) * 12 * 64  # 27 * 768 = 20,736 B


def make_prefix_constants_tensor(device) -> Any:
    """4 bf16 constant tiles: [ONES, IDENT, ZERO, CAUSAL (col > row -> -1e4, else 0.0)]."""
    import ttnn

    ri = torch.arange(TILE)[:, None]
    cj = torch.arange(TILE)[None, :]
    causal = torch.where(cj <= ri, 0.0, -1e4)
    t = torch.cat([torch.ones(TILE, TILE), torch.eye(TILE), torch.zeros(TILE, TILE), causal], dim=1).to(torch.bfloat16)
    return ttnn.from_torch(
        t.reshape(1, 1, TILE, 4 * TILE).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _gu4_col(q: int, t: int) -> int:
    """Quad q -> [up(2q), gate(2q), up(2q+1), gate(2q+1)] inside w_gu = [up(594) | gate(594)]."""
    p = 2 * q + (t >> 1)
    return p + C.L_I * (t & 1)


def _pack_prefix_gammas(weights: RDT2FoldedWeights) -> torch.Tensor:
    """Pack 27 RMSNorm vectors (13 * [ln1, ln2] + ln1_13) -> [27 * 112, 32] bf16 RM (64B pages)."""
    rows: List[torch.Tensor] = []
    for l, lay in enumerate(weights.prefix_layers):
        rows.append(lay.ln1_w.reshape(C.L_D, TILE))
        if l < C.L_FULL_LAYERS:
            assert lay.ln2_w is not None
            rows.append(lay.ln2_w.reshape(C.L_D, TILE))
    return torch.cat(rows, dim=0).to(torch.bfloat16).contiguous()


def _pack_prefix_biases(weights: RDT2FoldedWeights) -> torch.Tensor:
    """Pack compact 64B Q/V biases -> [13 * 128 + 16, 32] bf16 RM matching rp_defs.hpp BV_* offsets."""
    rows: List[torch.Tensor] = []
    for l, lay in enumerate(weights.prefix_layers):
        if l < C.L_FULL_LAYERS:
            assert lay.b_q is not None
            rows.append(lay.b_q.reshape(C.L_NQ, TILE))    # 112
            rows.append(lay.b_v.reshape(C.L_NKV, TILE))   # 16
        else:
            rows.append(lay.b_v.reshape(C.L_NKV, TILE))   # 16
    out = torch.cat(rows, dim=0).to(torch.bfloat16).contiguous()
    assert out.shape == (C.L_FULL_LAYERS * 128 + 16, TILE), out.shape
    return out


def pack_bucket_rope_and_ktab(
    weights: RDT2FoldedWeights,
    bucket: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build static per-bucket bf16 mRoPE ``[PT*8*32, 32]`` and k_bias ``T/D`` table ``[14*4*PT*8*32, 32]``."""
    pt = bucket // TILE
    cos_full, sin_signed = C.build_lm_bucket_mrope(bucket)  # [bucket, 128] fp32
    # Pack RoPE: page r*8 + {cos(0..3), sin_signed(4..7)}
    c_t = cos_full.reshape(pt, TILE, C.L_HD, TILE).permute(0, 2, 1, 3)      # [pt, 4, 32, 32]
    s_t = sin_signed.reshape(pt, TILE, C.L_HD, TILE).permute(0, 2, 1, 3)    # [pt, 4, 32, 32]
    rope_packed = torch.cat([c_t, s_t], dim=1).reshape(pt * 8 * TILE, TILE).to(torch.bfloat16).contiguous()

    # Pack K_bias T_l / D_l tables for all 14 layers: page ((l*4 + g)*PT + r)*8 + {T(0..3), D(4..7)}
    kt_layers: List[torch.Tensor] = []
    for lay in weights.prefix_layers:
        T_l, D_l = C.build_lm_k_bias_tables(lay.b_k_f32, cos_full, sin_signed)  # [4, bucket, 128] fp32
        t_t = T_l.reshape(C.L_HKV, pt, TILE, C.L_HD, TILE).permute(0, 1, 3, 2, 4)  # [4, pt, 4, 32, 32]
        d_t = D_l.reshape(C.L_HKV, pt, TILE, C.L_HD, TILE).permute(0, 1, 3, 2, 4)  # [4, pt, 4, 32, 32]
        kt_layers.append(torch.cat([t_t, d_t], dim=2))  # [4, pt, 8, 32, 32]
    ktab_packed = torch.stack(kt_layers, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous()
    return rope_packed, ktab_packed


class RDT2PrefixWeightsOnDevice:
    """Shared Stage 2 8-bank bfp8 weight arenas & consolidated 14L K_ALL/V_ALL caches across ALL buckets."""

    def __init__(
        self,
        device,
        weights: RDT2FoldedWeights,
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
            "rp/embed",
            ttnn.from_torch(
                weights.embed_tokens.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # 13 full-layer 8-bank bfp8 arenas [QKV | O | GU(pc=28) | DOWN0(K=270,pc=18) | DOWN1(K=324,pc=18)]
        self.wl: List[Any] = []
        offs_bytes: List[int] = []
        k0_rows = 270 * TILE
        for l in range(C.L_FULL_LAYERS):
            lay = weights.prefix_layers[l]
            assert lay.w_o is not None and lay.w_gu is not None and lay.w_down is not None
            arena, offs = pack_we_banklocal_8bank_arena(
                [
                    (lay.w_qkv, C.L_NQKV // 4, 16, 4, None),
                    (lay.w_o, C.L_D // 4, 16, 4, None),
                    (lay.w_gu, C.L_I // 2, 28, 4, _gu4_col),
                    (lay.w_down[:k0_rows, :], C.L_D // 4, 18, 4, None),
                    (lay.w_down[k0_rows:, :], C.L_D // 4, 18, 4, None),
                ],
                ncol=self.ncol,
                east_x=self.east_x,
                west_banks=self.west_banks,
                east_banks=self.east_banks,
                dtype=torch.bfloat16,
            )
            if l == 0:
                offs_bytes = [offs[1] * T8, offs[2] * T8, offs[3] * T8, offs[4] * T8]
            self.wl.append(
                registry.register(f"rp/wl_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b))
            )
        self.off_o, self.off_gu, self.off_down0, self.off_down1 = offs_bytes

        # Layer 13 K/V only arena
        a13, _ = pack_we_banklocal_8bank_arena(
            [(weights.prefix_layers[C.L_FULL_LAYERS].w_qkv, 2 * C.L_HKV, 16, 4, None)],
            ncol=self.ncol,
            east_x=self.east_x,
            west_banks=self.west_banks,
            east_banks=self.east_banks,
            dtype=torch.bfloat16,
        )
        self.w13 = registry.register("rp/w13", upload_bank_striped_arena(device, a13, dtype=ttnn.bfloat8_b))

        self.gam = registry.register(
            "rp/gam",
            ttnn.from_torch(
                _pack_prefix_gammas(weights),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.bvec = registry.register(
            "rp/bvec",
            ttnn.from_torch(
                _pack_prefix_biases(weights),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = registry.register("rp/consts", make_prefix_constants_tensor(device))

        # Shared scratch & consolidated 14L bfp8 K_ALL / V_ALL caches (read directly by Stage 3!)
        def alloc(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        rows = self.max_pt * TILE
        self.q_v = alloc("rp/q_v", [C.L_HQ * rows, C.L_HD_RAW], ttnn.bfloat16)
        self.ks_v = alloc("rp/ks_v", [C.L_HKV * rows, C.L_HD_RAW], ttnn.bfloat16)
        self.ctx_v = alloc("rp/ctx_v", [rows, C.L_HIDDEN], ttnn.bfloat16)
        self.k_all = alloc("rp/k_all", [C.L_KV_LAYERS * C.L_HKV * rows, C.L_HD_RAW], ttnn.bfloat8_b)
        self.v_all = alloc("rp/v_all", [C.L_KV_LAYERS * C.L_HKV * rows, C.L_HD_RAW], ttnn.bfloat8_b)


class RDT2PrefixProgram:
    """Persistent Stage 2 (``RDT2_PREFIX``) program for one compiled prompt bucket (416, 448, or 512)."""

    def __init__(
        self,
        device,
        shared: RDT2PrefixWeightsOnDevice,
        preset: C.RDT2CompiledPreset,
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
        self.bucket = preset.prefix_len
        dram = ttnn.DRAM_MEMORY_CONFIG

        rope_t, ktab_t = pack_bucket_rope_and_ktab(shared.weights, self.bucket)
        self.rope = registry.register(
            f"rp/b{self.bucket}/rope",
            ttnn.from_torch(rope_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
        )
        self.ktab = registry.register(
            f"rp/b{self.bucket}/ktab",
            ttnn.from_torch(ktab_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram),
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
        kv_g = (y // 2) if y < 8 else 0
        kvr = self._rect((0, 2 * kv_g), (self.ncol - 1, 2 * kv_g + 1))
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
            addr(sh.q_v),
            addr(sh.ks_v),
            addr(sh.ctx_v),
            addr(sh.k_all),
            addr(sh.v_all),
            addr(self.rope),
            addr(self.ktab),
            addr(sh.gam),
            addr(sh.bvec),
            addr(sh.consts),
            addr(sh.w13),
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
        for idx in (CB_IN08, CB_W8, CB_O8, CB_V8):
            cbs.append(cbd(T8, idx, bfp8, T8))
        for idx in (CB_IN0, CB_BIAS, CB_TD, CB_O16, CB_QKV_R, CB_K_ROT, CB_Q, CB_KS, CB_SS, CB_M, CB_OP, CB_EMB_IN):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_STAT, CB_R, CB_SCR, CB_PL, CB_OACC):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.extend(
            [
                cbd(4 * T16, CB_CONST, bf16, T16),
                cbd(SYNC_BYTES, CB_SYNC, bf16, SYNC_BYTES),
                cbd(24 * T32, CB_XRES, fp32, T32),
                cbd(16 * T16, CB_ROPE, bf16, T16),
                cbd(GAM_BYTES, CB_GAM, bf16, GAM_BYTES),
                cbd(108 * T8, CB_HOWN, bfp8, T8),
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
            f32_bits(C.L_NORM_EPS),
            f32_bits(1.0 / float(C.L_HIDDEN)),
            sh.off_o,
            sh.off_gu,
            sh.off_down0,
            sh.off_down1,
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
            ("RDT2_NCOL", str(self.ncol)),
            ("RDT2_EAST_X", str(sh.east_x)),
            ("RDT2_MM_FID", str(self.preset.mm_fidelity)),
            ("RDT2_ATT_FID", str(self.preset.att_fidelity)),
        ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=RP_KERNELS["ncrisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=RP_KERNELS["brisc"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                common_runtime_args=common,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=RP_KERNELS["trisc"],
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
            sh.q_v,
            sh.ks_v,
            sh.ctx_v,
            sh.k_all,
            sh.v_all,
            self.rope,
            self.ktab,
            sh.gam,
            sh.bvec,
            sh.consts,
            sh.w13,
            *sh.wl,
        ]

    def run(self, img_out, tokens) -> Tuple[Any, Any]:
        import ttnn

        ttnn.generic_op(self.io_tensors(img_out, tokens), self.program(img_out, tokens))
        return self.shared.k_all, self.shared.v_all
