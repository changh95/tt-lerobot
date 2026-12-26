"""Stage 2 (``LBV2_PREFIX``) host driver: shared 36L Qwen3-VL-4B weight arenas + per-bucket persistent program."""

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
from .vision_program import make_base_constants_tensor
from .weights import LingBotVLAv2FoldedWeights, pack_pair_striped_arena, row_bcast_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
LP_KERNELS = {r: str(KDIR / f"lp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

CB_IN08, CB_W8, CB_O8, CB_S16, CB_RES16, CB_KV8 = 0, 1, 2, 3, 4, 5
CB_O16, CB_O32, CB_X16, CB_SCR, CB_R = 6, 7, 8, 9, 10
CB_Q, CB_MSK, CB_SS, CB_M, CB_PL, CB_OP, CB_D, CB_D32 = 11, 12, 13, 14, 15, 16, 17, 18
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA, CB_STAT = 19, 20, 21, 22, 23
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def _gu_col(p: int, t: int) -> int:
    return p + C.V_I * t


def _vqkv_pair_order(ncol: int) -> List[int]:
    assert ncol in (11, 12), ncol
    order: List[int] = []
    qk_cur = 0
    v_cur = 0
    for x in range(ncol):
        qk_n = 40 // ncol + (1 if x < (40 % ncol) else 0)
        if ncol == 11:
            v_n = 1 if x < 7 else (2 if x < 10 else 3)
        else:
            v_n = 0 if x < 4 else 2
        for hi in range(qk_n):
            h = qk_cur + hi
            order.append(2 * h + 0)
            order.append(2 * h + 1)
        for vi in range(v_n):
            order.append(80 + v_cur + vi)
        qk_cur += qk_n
        v_cur += v_n
    assert qk_cur == 40 and v_cur == 16 and len(order) == C.V_NQKV // 2
    return order


class LingBotPrefixWeightsOnDevice:
    """Shared device weight arenas & KV caches for Stage 2 across ALL prompt buckets."""

    def __init__(
        self,
        device,
        weights: LingBotVLAv2FoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
        ncol: int = 11,
    ) -> None:
        import ttnn

        self.device = device
        self.max_pt = int(max_pt)
        self.ncol = int(ncol)
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.embed = registry.register(
            "lp/embed",
            ttnn.from_torch(
                weights.embed_tokens.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        alq = weights.align_query_embs
        if alq.shape[0] == 0:
            alq = torch.zeros(1, C.V_HIDDEN, dtype=torch.bfloat16)
        self.align_q = registry.register(
            "lp/align_q",
            ttnn.from_torch(
                alq.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        pair_order = _vqkv_pair_order(self.ncol)

        def _vqkv_col(p: int, t: int) -> int:
            orig_p = pair_order[p]
            return 2 * orig_p + t

        self.wv_qkv = []
        self.wv = []
        vvec_tiles = []
        for l, lay in enumerate(weights.prefix_layers):
            a_qkv = pack_pair_striped_arena([(lay.w_qkv, C.V_NQKV // 2, 16, _vqkv_col)])
            self.wv_qkv.append(
                registry.register(f"lp/wvqkv_{l}", upload_bank_striped_arena(device, a_qkv, dtype=ttnn.bfloat8_b))
            )
            if l < C.V_L - 1:
                assert lay.w_o is not None and lay.w_gu is not None and lay.w_down is not None
                a_rest = pack_pair_striped_arena(
                    [
                        (lay.w_o, C.V_D // 2, 16, _pair_col),
                        (lay.w_gu, C.V_I, 16, _gu_col),
                        (lay.w_down, C.V_D // 2, 19, _pair_col),
                    ]
                )
                self.wv.append(
                    registry.register(f"lp/wv_{l}", upload_bank_striped_arena(device, a_rest, dtype=ttnn.bfloat8_b))
                )
            vvec_tiles.append(
                torch.cat(
                    [
                        row_bcast_tiles(lay.q_norm_w_scaled),
                        row_bcast_tiles(lay.k_norm_w),
                    ],
                    dim=0,
                )
            )

        self.vvec = registry.register(
            "lp/vvec",
            ttnn.from_torch(
                torch.cat(vvec_tiles, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = (
            consts if consts is not None else registry.register("lp/consts", make_base_constants_tensor(device))
        )

        def scratch(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        rows = self.max_pt * TILE
        self.x_v = scratch("lp/x_v", [rows, C.V_HIDDEN], ttnn.bfloat16)
        self.xn_v = scratch("lp/xn_v", [rows, C.V_HIDDEN], ttnn.bfloat8_b)
        self.q_v = scratch("lp/q_v", [C.V_HQ * rows, C.V_HD_RAW], ttnn.bfloat8_b)
        self.ctx_v = scratch("lp/ctx_v", [rows, C.V_NQ * TILE], ttnn.bfloat8_b)
        self.h_v = scratch("lp/h_v", [rows, C.V_INTER], ttnn.bfloat8_b)
        self.k_all = scratch("lp/k_all", [C.V_L * self.max_pt * TILE, C.V_NKV * TILE], ttnn.bfloat8_b)
        self.v_all = scratch("lp/v_all", [C.V_L * self.max_pt * TILE, C.V_NKV * TILE], ttnn.bfloat8_b)


class LingBotPrefixProgram:
    """Persistent ``LBV2_PREFIX`` stage for one compiled prompt bucket."""

    def __init__(
        self,
        device,
        shared: LingBotPrefixWeightsOnDevice,
        preset: C.LingBotVLAv2CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        assert self.ncol == shared.ncol
        self.pt = preset.pt
        self.nb = preset.nb_vlm
        self.rpb = preset.rpb_vlm
        self.mt = preset.mt_vlm
        self.p_tok = preset.prefix_len
        self.arena_bytes = 1_015_808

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

    def _common_args(self, img_tile, deep_tiles, tokens, mask_2d, cos_p, sin_p) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.x_v),
            addr(sh.xn_v),
            addr(sh.q_v),
            addr(sh.ctx_v),
            addr(sh.h_v),
            addr(sh.k_all),
            addr(sh.v_all),
            addr(tokens),
            addr(sh.embed),
            addr(sh.align_q),
            addr(img_tile),
            addr(deep_tiles[0]),
            addr(deep_tiles[1]),
            addr(deep_tiles[2]),
            addr(mask_2d),
            addr(cos_p),
            addr(sin_p),
            addr(sh.vvec),
            addr(sh.consts),
            *[addr(t) for t in sh.wv_qkv],
            *[addr(t) for t in sh.wv],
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
        ]
        for idx in (CB_IN08, CB_W8, CB_O8, CB_KV8, CB_Q):
            cbs.append(cbd(T8, idx, bfp8, T8))
        for idx in (CB_S16, CB_RES16, CB_O16, CB_X16, CB_MSK, CB_SS, CB_M, CB_OP, CB_D):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_O32, CB_SCR, CB_R, CB_PL, CB_D32, CB_STAT):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(self.arena_bytes, CB_ARENA, bf16, self.arena_bytes))
        return cbs

    def program(self, img_tile, deep_tiles, tokens, mask_2d, cos_p, sin_p):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.shared.max_pt,
            self.nb,
            self.rpb,
            self.mt,
            self.p_tok,
            f32_bits(C.V_RMS_EPS),
            f32_bits(1.0 / float(C.V_HIDDEN)),
            f32_bits(1.0 / float(C.V_HD_RAW)),
            self.arena_bytes,
            *ttnn.TensorAccessorArgs(self.shared.x_v).get_compile_time_args(),
        ]
        common = self._common_args(img_tile, deep_tiles, tokens, mask_2d, cos_p, sin_p)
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
            ("LBV2_NCOL", str(self.ncol)),
            ("LBV2_MM_FID", str(self.preset.mm_fidelity)),
            ("LBV2_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=LP_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LP_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=LP_KERNELS["trisc"],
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

    def io_tensors(self, img_tile, deep_tiles, tokens, mask_2d, cos_p, sin_p) -> List:
        sh = self.shared
        return [
            img_tile,
            *deep_tiles,
            tokens,
            mask_2d,
            cos_p,
            sin_p,
            sh.x_v,
            sh.xn_v,
            sh.q_v,
            sh.ctx_v,
            sh.h_v,
            sh.k_all,
            sh.v_all,
            sh.embed,
            sh.align_q,
            sh.vvec,
            sh.consts,
            *sh.wv_qkv,
            *sh.wv,
        ]

    def run(self, img_tile, deep_tiles, tokens, mask_2d, cos_p, sin_p) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(img_tile, deep_tiles, tokens, mask_2d, cos_p, sin_p),
            self.program(img_tile, deep_tiles, tokens, mask_2d, cos_p, sin_p),
        )
