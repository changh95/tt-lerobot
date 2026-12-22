"""Stage 3 (``G05_EXPERT``) host driver: permanent-L1 AdaRMS 24L Flow Action Expert x runtime N steps."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import (
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    kernel_source_digest,
    upload_bank_striped_arena,
)
from . import config as C
from .vision_program import make_g05_constants_tensor
from .weights import G05FoldedWeights, pack_direct_regions, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
GE_KERNELS = {r: str(KDIR / f"ge_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match ge_defs.hpp (immutable producer->consumer CB partitioning 0..29)
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_PART = 0, 1, 2, 3, 4, 5
CB_Q, CB_KV, CB_MSK, CB_RSTD, CB_STAT = 6, 7, 8, 9, 10
CB_O16, CB_O32 = 11, 12
CB_XRES, CB_SS, CB_M, CB_PL, CB_OP, CB_PM, CB_D, CB_IR, CB_SCR = 13, 14, 15, 16, 17, 18, 19, 20, 21
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA, CB_XN, CB_CTX, CB_HDOWN, CB_X32 = 22, 23, 24, 25, 26, 27, 28, 29
OPD_BYTES = 256
SYNC_BYTES = 32 * 16
T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 458_752  # 448 KB (worst op K_ATTN nkt=9 -> ~396 KB)


class G05ExpertWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 3 across ALL prompt buckets & runtime step counts."""

    def __init__(
        self,
        device,
        weights: G05FoldedWeights,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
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

        # Input/output projections in bf16 (matching author FP32 islands)
        wt_in = w_tiles(weights.w_exp_in)  # [1, 32, 32, 32]
        self.win = registry.register(
            "ge/win",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_in[0:1, n] for n in range(C.E_D)]], dtype=torch.bfloat16), dtype=ttnn.bfloat16
            ),
        )
        wt_out = w_tiles(weights.w_exp_out)  # [32, 1, 32, 32]
        self.wout = registry.register(
            "ge/wout",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_out[:, 0]]], dtype=torch.bfloat16), dtype=ttnn.bfloat16
            ),
        )
        self.b_in = up_bf16("ge/b_in", row_bcast_tiles(weights.b_exp_in).reshape(-1, TILE))
        self.b_out = up_bf16("ge/b_out", row_bcast_tiles(weights.b_exp_out).reshape(TILE, TILE))
        self.dim_mask = registry.register(
            "ge/dim_mask",
            ttnn.from_torch(
                C.make_libero_dim_valid_mask().contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=dram,
            ),
        )

        # 24 Expert layers in bfp8 (8-bank striped) + QK-norm weight table (bf16)
        self.we = []
        qknorm_tiles: List[torch.Tensor] = []
        for l, lay in enumerate(weights.expert_layers):
            qknorm_tiles.append(row_bcast_tiles(lay.q_norm_scaled))  # 8 tiles
            qknorm_tiles.append(row_bcast_tiles(lay.k_norm_1p))  # 8 tiles

            wt_qkv = w_tiles(lay.w_qkv)  # [32, 160, 32, 32]
            qkv_items = []
            for p in range(80):
                item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                item[0::2] = wt_qkv[:, 2 * p]
                item[1::2] = wt_qkv[:, 2 * p + 1]
                qkv_items.append(item)

            wt_o = w_tiles(lay.w_o)  # [64, 32, 32, 32]
            o_items = [wt_o[:, n] for n in range(C.E_D)]

            wt_gu = w_tiles(lay.w_gu)  # [32, 256, 32, 32] ([up(128)|gate(128)])
            gu_items = []
            for p in range(C.E_I):
                item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                item[0::2] = wt_gu[:, p]
                item[1::2] = wt_gu[:, C.E_I + p]
                gu_items.append(item)

            wt_dn = w_tiles(lay.w_down)  # [128, 32, 32, 32]
            dn_items = [wt_dn[kg * 64 : (kg + 1) * 64, n] for kg in range(2) for n in range(C.E_D)]

            arena = pack_direct_regions([qkv_items, o_items, gu_items, dn_items], dtype=torch.float32)
            self.we.append(registry.register(f"ge/we_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b)))

        self.qknorm = up_bf16("ge/qknorm", torch.cat(qknorm_tiles, dim=0).reshape(-1, TILE))
        # Pre-allocated fixed-address AdaRMS table [MAX_NUM_STEPS * 146 * 32 * 32, 32] bf16
        self.ada = scratch("ge/ada", [C.MAX_NUM_STEPS * C.E_ADA_VECS_PER_STEP * C.E_D * TILE, TILE], ttnn.bfloat16)
        self.consts = consts if consts is not None else registry.register("ge/consts", make_g05_constants_tensor(device))

        # DRAM scratch (tiny because RT = 1!)
        self.xt = scratch("ge/xt", [TILE, TILE], ttnn.float32)
        self.q_e = scratch("ge/q_e", [TILE, 2048], ttnn.bfloat16)
        self.g_e = scratch("ge/g_e", [TILE, 2048], ttnn.bfloat16)
        self.ks_e = scratch("ge/ks_e", [TILE, 512], ttnn.bfloat16)
        self.vs_e = scratch("ge/vs_e", [TILE, 512], ttnn.bfloat16)

    def upload_step_schedule(self, num_steps: int, dt: Optional[float] = None) -> None:
        """Recompute & upload per-step AdaRMS modulation tables into fixed-address DRAM (zero recompile!)."""
        import ttnn

        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        ada_t = self.weights.build_adarms_schedule_tiles(num_steps, dt)
        host = ttnn.from_torch(ada_t.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.ada)


class G05ExpertProgram:
    """Persistent ``G05_EXPERT`` stage for one compiled ``PT`` and runtime ``(num_steps, dt)``."""

    def __init__(
        self,
        device,
        shared: G05ExpertWeightsOnDevice,
        preset: C.G05CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt

        self._noc: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for x in range(self.ncol):
            for y in range(10):
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self._noc[(x, y)] = (int(nc.x), int(nc.y))

    def _rect(self, lo: Tuple[int, int], hi: Tuple[int, int]) -> List[int]:
        a, b = self._noc[lo], self._noc[hi]
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]

    def _core_args(self, x: int, y: int) -> List[int]:
        hub = self._noc[(self.ncol - 1, 9)]
        g = self._rect((0, 0), (self.ncol - 1, 9))
        return [
            x,
            y,
            y * self.ncol + x,
            hub[0],
            hub[1],
            g[0],
            g[1],
            g[2],
            g[3],
            *[self._noc[(x, yy)][1] for yy in range(10)],
        ]

    def _common_args(
        self,
        *,
        num_steps: int,
        dt: float,
        noise,
        out,
        pmask,
        cos_e,
        sin_e,
        k_caches: Sequence,
        v_caches: Sequence,
    ) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            int(num_steps),
            f32_bits(dt),
            addr(noise),
            addr(out),
            addr(sh.xt),
            addr(sh.q_e),
            addr(sh.g_e),
            addr(sh.ks_e),
            addr(sh.vs_e),
            addr(pmask),
            addr(cos_e),
            addr(sin_e),
            addr(sh.dim_mask),
            addr(sh.b_in),
            addr(sh.b_out),
            addr(sh.qknorm),
            addr(sh.ada),
            addr(sh.consts),
            addr(sh.win),
            addr(sh.wout),
            *[addr(t) for t in sh.we],
            *[addr(t) for t in k_caches],
            *[addr(t) for t in v_caches],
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
            cbd(T16, CB_W16, bf16, T16),
        ]
        for idx in (CB_IN0, CB_S16, CB_Q, CB_KV, CB_MSK, CB_O16, CB_SS, CB_M, CB_OP, CB_PM):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_PART, CB_O32, CB_PL, CB_D, CB_IR, CB_SCR, CB_X32):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        cbs.append(cbd(C.E_D * T16, CB_XN, bf16, T16))
        cbs.append(cbd(C.E_NQ * T16, CB_CTX, bf16, T16))
        cbs.append(cbd(C.E_I * T16, CB_HDOWN, bf16, T16))
        cbs.append(cbd(2 * T32, CB_XRES, fp32, T32))  # 2-slot ping-pong residual!
        cbs.append(cbd(1 * T32, CB_RSTD, fp32, T32))
        cbs.append(cbd(C.E_D * T32, CB_STAT, fp32, T32))
        return cbs

    def program(
        self,
        *,
        num_steps: int,
        dt: float,
        noise,
        out,
        pmask,
        cos_e,
        sin_e,
        k_caches: Sequence,
        v_caches: Sequence,
    ):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            f32_bits(C.E_RMS_EPS),
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.shared.xt).get_compile_time_args(),
        ]
        common = self._common_args(
            num_steps=num_steps,
            dt=dt,
            noise=noise,
            out=out,
            pmask=pmask,
            cos_e=cos_e,
            sin_e=sin_e,
            k_caches=k_caches,
            v_caches=v_caches,
        )
        rt = ttnn.RuntimeArgs()
        rt_empty = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_empty[x][y] = []

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_PART, CB_PL, CB_XRES, CB_RSTD):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
            math_approx_mode=False,
        )
        cc.unpack_to_dest_mode = modes

        kver = kernel_source_digest([KDIR / "g05_common.hpp", KDIR / "ge_defs.hpp", *GE_KERNELS.values()])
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
                kernel_source=GE_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=GE_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=GE_KERNELS["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_empty,
                common_runtime_args=common[:2],
                defines=defines,
                config=cc,
            ),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=self._cb_descriptors())

    def io_tensors(
        self,
        *,
        noise,
        out,
        pmask,
        cos_e,
        sin_e,
        k_caches: Sequence,
        v_caches: Sequence,
    ) -> List:
        sh = self.shared
        return [
            noise,
            out,
            pmask,
            cos_e,
            sin_e,
            sh.xt,
            sh.q_e,
            sh.g_e,
            sh.ks_e,
            sh.vs_e,
            sh.dim_mask,
            sh.b_in,
            sh.b_out,
            sh.qknorm,
            sh.ada,
            sh.consts,
            sh.win,
            sh.wout,
            *sh.we,
            *k_caches,
            *v_caches,
        ]

    def run(
        self,
        *,
        num_steps: int,
        dt: float,
        noise,
        out,
        pmask,
        cos_e,
        sin_e,
        k_caches: Sequence,
        v_caches: Sequence,
    ) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(
                noise=noise,
                out=out,
                pmask=pmask,
                cos_e=cos_e,
                sin_e=sin_e,
                k_caches=k_caches,
                v_caches=v_caches,
            ),
            self.program(
                num_steps=num_steps,
                dt=dt,
                noise=noise,
                out=out,
                pmask=pmask,
                cos_e=cos_e,
                sin_e=sin_e,
                k_caches=k_caches,
                v_caches=v_caches,
            ),
        )
