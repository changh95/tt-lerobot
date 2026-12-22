"""Stage 2 (``DM05_PREFIX``) host driver: weight arenas, DRAM scratch, & persistent ``ttnn.generic_op``."""

from __future__ import annotations

import struct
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
from .weights import DM05FoldedWeights, pack_pair_striped_arena, row_bcast_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
DP_KERNELS = {r: str(KDIR / f"dp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match dp_defs.hpp
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_PART = 0, 1, 2, 3, 4, 5
CB_O16, CB_O32, CB_X32, CB_SCR, CB_R = 6, 7, 8, 9, 10
CB_Q, CB_KV, CB_MSK, CB_SS, CB_M, CB_PL, CB_OP, CB_PM, CB_D = 11, 12, 13, 14, 15, 16, 17, 18, 19
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA, CB_STAT = 20, 21, 22, 23, 24
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def _gu_col(p: int, t: int) -> int:
    return p + C.V_I * t  # [up(320) | gate(320)]


def _bf16_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0] >> 16)


class DM05PrefixWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 2 across ALL prompt buckets."""

    def __init__(
        self,
        device,
        weights: DM05FoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.max_pt = int(max_pt)
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.embed = registry.register(
            "dp/embed",
            ttnn.from_torch(
                weights.embed_tokens.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # 34 bf16 QKV arenas + 33 bfp8 (VO, VGU, VDOWN) arenas
        self.wv_qkv = []
        self.wv = []
        vvec_tiles = []
        for l, lay in enumerate(weights.vlm_layers):
            a_qkv = pack_pair_striped_arena([(lay.w_qkv, C.V_NQKV // 2, 16, _pair_col)])
            self.wv_qkv.append(
                registry.register(f"dp/wvqkv_{l}", upload_bank_striped_arena(device, a_qkv, dtype=ttnn.bfloat16))
            )
            if l < C.V_L - 1:
                a_rest = pack_pair_striped_arena(
                    [
                        (lay.w_o, C.V_D // 2, 16, _pair_col),
                        (lay.w_gu, C.V_I, 16, _gu_col),
                        (lay.w_down, C.V_D // 2, 16, _pair_col),
                    ]
                )
                self.wv.append(
                    registry.register(f"dp/wv_{l}", upload_bank_striped_arena(device, a_rest, dtype=ttnn.bfloat8_b))
                )
            vvec_tiles.append(
                torch.cat(
                    [
                        row_bcast_tiles(lay.q_norm_w_scaled),
                        row_bcast_tiles(lay.k_norm_w),
                        row_bcast_tiles(lay.post_attn_ln_w),
                        row_bcast_tiles(lay.post_mlp_ln_w),
                    ],
                    dim=0,
                )
            )

        self.vvec = registry.register(
            "dp/vvec",
            ttnn.from_torch(
                torch.cat(vvec_tiles, dim=0).reshape(-1, TILE).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.consts = (
            consts if consts is not None else registry.register("dp/consts", make_base_constants_tensor(device))
        )

        def scratch(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        max_mt = ((self.max_pt + 2) // 3) * 3
        rows = max_mt * TILE
        self.x_v = scratch("dp/x_v", [rows, C.V_HIDDEN], ttnn.float32)
        self.xn_v = scratch("dp/xn_v", [rows, C.V_HIDDEN], ttnn.bfloat16)
        self.temp_v = scratch("dp/temp_v", [rows, C.V_HIDDEN], ttnn.float32)
        self.q_v = scratch("dp/q_v", [C.V_HQ * rows, C.V_HD_RAW], ttnn.bfloat16)
        self.ctx_v = scratch("dp/ctx_v", [rows, C.V_NQ * TILE], ttnn.bfloat16)
        self.h_v = scratch("dp/h_v", [rows, C.V_INTER], ttnn.bfloat16)

        # Consolidated 34-layer K/V cache buffers shared between DM05_PREFIX -> DM05_EXPERT!
        self.k_all = scratch("dp/k_all", [C.V_L * self.max_pt * TILE, C.V_NKV * TILE], ttnn.bfloat16)
        self.v_all = scratch("dp/v_all", [C.V_L * self.max_pt * TILE, C.V_NKV * TILE], ttnn.bfloat16)


class DM05PrefixProgram:
    """Persistent ``DM05_PREFIX`` stage for one compiled prompt bucket."""

    def __init__(
        self,
        device,
        shared: DM05PrefixWeightsOnDevice,
        preset: C.DM05CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.nb = preset.nb_vlm
        self.rpb = preset.rpb_vlm
        self.mt = preset.mt_vlm
        self.p_tok = preset.prefix_len
        # Worst L1 op: W_VATTN at PT=24 (~1,088 KB); PT=18 (~880 KB)
        self.arena_bytes = 950_272 if self.pt <= 18 else (1_048_576 if self.pt <= 20 else 1_146_880)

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

    def _common_args(self, img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.x_v),
            addr(sh.xn_v),
            addr(sh.temp_v),
            addr(sh.q_v),
            addr(sh.ctx_v),
            addr(sh.h_v),
            addr(sh.k_all),
            addr(sh.v_all),
            addr(tokens),
            addr(sh.embed),
            addr(img_rm),
            addr(mask_2d),
            addr(cos_sl),
            addr(sin_sl),
            addr(cos_fu),
            addr(sin_fu),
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
            cbd(T8, CB_W8, bfp8, T8),
        ]
        for idx in (CB_IN0, CB_W16, CB_S16, CB_O16, CB_Q, CB_KV, CB_MSK, CB_SS, CB_M, CB_OP, CB_PM):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_PART, CB_O32, CB_X32, CB_SCR, CB_R, CB_PL, CB_D, CB_STAT):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(self.arena_bytes, CB_ARENA, bf16, self.arena_bytes))
        return cbs

    def program(self, img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu):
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
            _bf16_bits(C.V_EMB_SCALE),
            self.arena_bytes,
            *ttnn.TensorAccessorArgs(self.shared.x_v).get_compile_time_args(),
        ]
        common = self._common_args(img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu)
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_empty[x][y] = []

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_PART, CB_PL):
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
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=DP_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=DP_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=DP_KERNELS["trisc"],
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

    def io_tensors(self, img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu) -> List:
        sh = self.shared
        return [
            img_rm,
            tokens,
            mask_2d,
            cos_sl,
            sin_sl,
            cos_fu,
            sin_fu,
            sh.x_v,
            sh.xn_v,
            sh.temp_v,
            sh.q_v,
            sh.ctx_v,
            sh.h_v,
            sh.k_all,
            sh.v_all,
            sh.embed,
            sh.vvec,
            sh.consts,
            *sh.wv_qkv,
            *sh.wv,
        ]

    def run(self, img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu),
            self.program(img_rm, tokens, mask_2d, cos_sl, sin_sl, cos_fu, sin_fu),
        )
