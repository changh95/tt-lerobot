"""Stage 2 (``SMOL_PREFIX``) host driver: bfp8 VLM weight arenas, DRAM scratch, & persistent ``ttnn.generic_op``."""

from __future__ import annotations

import os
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
from .vision_program import make_constants_tensor
from .weights import SmolVLAFoldedWeights, pack_pair_striped_arena

KDIR = Path(__file__).resolve().parent / "kernels"
SP_KERNELS = {r: str(KDIR / f"sp_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match sp_defs.hpp
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_O16, CB_O32 = 0, 1, 2, 3, 4, 5, 6
CB_X32, CB_SCR, CB_R, CB_Q, CB_KV, CB_MSK = 7, 8, 9, 10, 11, 12
CB_SS, CB_M, CB_PL, CB_OP, CB_PM, CB_D = 13, 14, 15, 16, 17, 18
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA, CB_O8, CB_KV8, CB_IN08 = 19, 20, 21, 22, 23, 24, 25
OPD_BYTES = 256
SYNC_BYTES = 64 * 16
T8, T16, T32 = 1088, 2048, 4096


def _pair_col(p: int, t: int) -> int:
    return 2 * p + t


def _single_col(p: int, t: int) -> int:
    return p


def _gu_col(p: int, t: int) -> int:
    return p + C.V_I * t  # [up(80) | gate(80)]


class SmolPrefixWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 2 across ALL prompt buckets."""

    def __init__(
        self,
        device,
        weights: SmolVLAFoldedWeights,
        max_pt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.max_pt = int(max_pt)
        dram = ttnn.DRAM_MEMORY_CONFIG

        self.embed = registry.register(
            "sp/embed",
            ttnn.from_torch(
                weights.embed_tokens.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )
        self.wstate = registry.register(
            "sp/wstate",
            upload_bank_striped_arena(
                device,
                pack_pair_striped_arena([(weights.w_state_2t, C.V_D // 2, 2, _pair_col, 2)], dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
            ),
        )
        # All 16 VLM layer arenas in bfp8_b (160 MB vs 301 MB bf16), VO/VDOWN ct=1 for 11-col balance,
        # and fused W_CROSS_KV [w_cross_k | w_cross_v] on odd layers!
        self.wv = []
        for l, lay in enumerate(weights.vlm_layers):
            if l < C.V_L - 1:
                specs = [
                    (lay.w_qkv, C.V_NQKV // 2, 10, _pair_col, 2),
                    (lay.w_o, C.V_D, 10, _single_col, 1),
                    (lay.w_gu, C.V_I, 10, _gu_col, 2),
                    (lay.w_down, C.V_D, 16, _single_col, 1),
                ]
                if l % 2 == 1:
                    assert lay.w_cross_k is not None and lay.w_cross_v is not None
                    w_ckv = torch.cat([lay.w_cross_k, lay.w_cross_v], dim=1).contiguous()
                    specs.append((w_ckv, C.V_NKV, 10, _pair_col, 2))
            else:
                assert lay.w_cross_k is not None and lay.w_cross_v is not None
                w_ckv = torch.cat([lay.w_cross_k, lay.w_cross_v], dim=1).contiguous()
                specs = [
                    (lay.w_qkv, C.V_NQKV // 2, 10, _pair_col, 2),
                    (w_ckv, C.V_NKV, 10, _pair_col, 2),
                ]
            a = pack_pair_striped_arena(specs, dtype=torch.float32)
            self.wv.append(registry.register(f"sp/wv_{l}", upload_bank_striped_arena(device, a, dtype=ttnn.bfloat8_b)))

        self.consts = consts if consts is not None else registry.register("sp/consts", make_constants_tensor(device))

        def scratch(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        max_mt = ((self.max_pt + 7) // 8) * 8 if self.max_pt > 8 else self.max_pt
        rows = max_mt * TILE
        self.x_v = scratch("sp/x_v", [rows, C.V_HIDDEN], ttnn.float32)
        self.xn_v = scratch("sp/xn_v", [rows, C.V_HIDDEN], ttnn.bfloat8_b)
        self.q_v = scratch("sp/q_v", [C.V_HQ * rows, 64], ttnn.bfloat16)
        self.ctx_v = scratch("sp/ctx_v", [rows, C.V_HIDDEN], ttnn.bfloat8_b)
        self.h_v = scratch("sp/h_v", [rows, 2560], ttnn.bfloat8_b)
        self.k_tmp = scratch("sp/k_tmp", [self.max_pt * TILE, 320], ttnn.bfloat16)
        self.v_tmp = scratch("sp/v_tmp", [self.max_pt * TILE, 320], ttnn.bfloat16)
        # 16 persistent bfp8 K/V caches shared between SMOL_PREFIX -> SMOL_EXPERT (fits permanently in Expert L1!)
        self.k_caches = [scratch(f"sp/kc_{l}", [self.max_pt * TILE, 320], ttnn.bfloat8_b) for l in range(C.V_L)]
        self.v_caches = [scratch(f"sp/vc_{l}", [self.max_pt * TILE, 320], ttnn.bfloat8_b) for l in range(C.V_L)]


class SmolPrefixProgram:
    """Persistent ``SMOL_PREFIX`` stage for one compiled prompt bucket."""

    def __init__(
        self,
        device,
        shared: SmolPrefixWeightsOnDevice,
        preset: C.SmolVLACompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.img_t = preset.num_cameras * 2
        self.lt = preset.prompt_bucket // TILE
        self.pt = preset.pt
        self.rpb = (self.pt + 7) // 8
        self.nb = (self.pt + self.rpb - 1) // self.rpb
        self.mt = self.nb * self.rpb
        self.arena_bytes = 524_288 if self.rpb == 1 else 786_432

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

    def _common_args(self, tokens, state_2t, mask_2d, cos_p, sin_p) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            addr(sh.x_v),
            addr(sh.xn_v),
            addr(sh.q_v),
            addr(sh.ctx_v),
            addr(sh.h_v),
            addr(sh.k_tmp),
            addr(sh.v_tmp),
            addr(tokens),
            addr(sh.embed),
            addr(state_2t),
            addr(mask_2d),
            addr(cos_p),
            addr(sin_p),
            addr(sh.consts),
            addr(sh.wstate),
            *[addr(t) for t in sh.wv],
            *[addr(t) for t in sh.k_caches],
            *[addr(t) for t in sh.v_caches],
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
            cbd(T8, CB_O8, bfp8, T8),
            cbd(T8, CB_KV8, bfp8, T8),
            cbd(T8, CB_IN08, bfp8, T8),
        ]
        for idx in (CB_IN0, CB_W16, CB_S16, CB_O16, CB_Q, CB_KV, CB_MSK, CB_SS, CB_M, CB_OP, CB_PM):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_O32, CB_X32, CB_SCR, CB_R, CB_PL, CB_D):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(self.arena_bytes, CB_ARENA, bf16, self.arena_bytes))
        return cbs

    def program(self, tokens, state_2t, mask_2d, cos_p, sin_p):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.img_t,
            self.lt,
            self.pt,
            self.nb,
            self.rpb,
            self.mt,
            self.preset.prompt_bucket,
            f32_bits(C.V_RMS_EPS),
            f32_bits(1.0 / float(C.V_HIDDEN)),
            f32_bits(C.V_EMB_SCALE),
            self.arena_bytes,
            *ttnn.TensorAccessorArgs(self.shared.x_v).get_compile_time_args(),
        ]
        common = self._common_args(tokens, state_2t, mask_2d, cos_p, sin_p)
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

        defines = [
            ("SMOL_NCOL", str(self.ncol)),
            ("SMOL_MM_FID", str(self.preset.mm_fidelity)),
            ("SMOL_ATT_FID", str(self.preset.att_fidelity)),
        ]
        if os.environ.get("SMOLVLA_PROFILE") == "1":
            defines.append(("SMOL_PROFILE", "1"))
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=SP_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=SP_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=SP_KERNELS["trisc"],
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

    def io_tensors(self, tokens, state_2t, mask_2d, cos_p, sin_p) -> List:
        sh = self.shared
        return [
            tokens,
            state_2t,
            mask_2d,
            cos_p,
            sin_p,
            sh.x_v,
            sh.xn_v,
            sh.q_v,
            sh.ctx_v,
            sh.h_v,
            sh.k_tmp,
            sh.v_tmp,
            sh.embed,
            sh.wstate,
            sh.consts,
            *sh.wv,
            *sh.k_caches,
            *sh.v_caches,
        ]

    def run(self, tokens, state_2t, mask_2d, cos_p, sin_p) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(tokens, state_2t, mask_2d, cos_p, sin_p),
            self.program(tokens, state_2t, mask_2d, cos_p, sin_p),
        )
