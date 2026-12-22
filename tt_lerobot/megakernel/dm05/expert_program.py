"""Stage 3 (``DM05_EXPERT``) host driver: 34L Gemma3-1B AdaRMSNorm Action Expert with permanent L1 residual."""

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
from .weights import DM05FoldedWeights, pack_direct_regions, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
DE_KERNELS = {r: str(KDIR / f"de_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match de_defs.hpp
CB_IN0, CB_W8, CB_W16, CB_S16, CB_S32, CB_PART = 0, 1, 2, 3, 4, 5
CB_X32, CB_STAT, CB_Q, CB_KV, CB_MSK = 6, 7, 8, 9, 10
CB_HEAD, CB_SS, CB_M, CB_PL, CB_OP, CB_PM, CB_D = 11, 12, 13, 14, 15, 16, 17
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 18, 19, 20, 21
CB_ACT, CB_XRES, CB_TMP, CB_RSTD = 22, 23, 24, 25
CB_SCR, CB_O16, CB_O32 = 26, 27, 28
OPD_BYTES = 256
SYNC_BYTES = 32 * 16
T8, T16, T32 = 1088, 2048, 4096
MOD_VECS_PER_STEP = C.E_L * 6 + 2  # 206


class DM05ExpertWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 3 across ALL prompt/action buckets & step counts."""

    def __init__(
        self,
        device,
        weights: DM05FoldedWeights,
        max_pt: int,
        max_rt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_pt = int(max_pt)
        self.max_rt = int(max_rt)
        dram = ttnn.DRAM_MEMORY_CONFIG

        wt_in = w_tiles(weights.w_action_in_masked)
        self.win = registry.register(
            "de/win",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_in[0:1, n] for n in range(C.E_D)]]), dtype=ttnn.bfloat16
            ),
        )
        wt_out = w_tiles(weights.w_action_out)
        self.wout = registry.register(
            "de/wout",
            upload_bank_striped_arena(device, pack_direct_regions([[wt_out[:, 0]]]), dtype=ttnn.bfloat16),
        )

        # 34 Expert layer bfp8 bank-striped arenas: [QKV(64x64), O(32x64), GU(128x64), DOWN(64x64)]
        self.we = []
        evec_tiles = []
        for l, lay in enumerate(weights.expert_layers):
            wt_qkv = w_tiles(lay.w_qkv)  # [32, 128, 32, 32]
            # 16 heads x 4 pairs = 64 items, each item = 2 * 32 = 64 tiles interleaved [c0, c1]
            qkv_items = []
            for h in range(C.E_HQ + 2 * C.E_HKV):
                for p in range(4):
                    c0 = h * C.E_HD + 2 * p
                    c1 = c0 + 1
                    item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.bfloat16)
                    item[0::2] = wt_qkv[:, c0].to(torch.bfloat16)
                    item[1::2] = wt_qkv[:, c1].to(torch.bfloat16)
                    qkv_items.append(item)
            wt_o = w_tiles(lay.w_o)  # [64, 32, 32, 32]
            o_items = [wt_o[:, n].to(torch.bfloat16) for n in range(C.E_D)]
            wt_gu = w_tiles(lay.w_gu)  # [32, 256, 32, 32] = [up(128) | gate(128)]
            gu_items = []
            for p in range(C.E_I):
                item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.bfloat16)
                item[0::2] = wt_gu[:, p].to(torch.bfloat16)
                item[1::2] = wt_gu[:, C.E_I + p].to(torch.bfloat16)
                gu_items.append(item)
            wt_dn = w_tiles(lay.w_down)  # [128, 32, 32, 32]
            dn_items = [wt_dn[kg * 64 : (kg + 1) * 64, n].to(torch.bfloat16) for kg in range(2) for n in range(C.E_D)]
            arena = pack_direct_regions([qkv_items, o_items, gu_items, dn_items], dtype=torch.bfloat16)
            self.we.append(registry.register(f"de/we_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b)))
            evec_tiles.append(torch.cat([row_bcast_tiles(lay.q_norm_w_scaled), row_bcast_tiles(lay.k_norm_w)], dim=0))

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

        self.evec = up_bf16("de/evec", torch.cat(evec_tiles, dim=0).reshape(-1, TILE))
        self.b_in = up_bf16("de/b_in", row_bcast_tiles(weights.b_action_in).reshape(-1, TILE))
        self.b_out = up_bf16("de/b_out", row_bcast_tiles(weights.b_action_out).reshape(TILE, TILE))
        self.mod_tab = registry.register(
            "de/mod_tab",
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([C.MAX_NUM_STEPS * MOD_VECS_PER_STEP * C.E_D * TILE, TILE]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                dram,
            ),
        )
        self.consts = (
            consts if consts is not None else registry.register("de/consts", make_base_constants_tensor(device))
        )

        def scratch(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        rows = self.max_rt * TILE
        self.xt = scratch("de/xt", [rows, TILE], ttnn.float32)
        self.xt16 = scratch("de/xt16", [rows, TILE], ttnn.bfloat16)
        self.q_e = scratch("de/q_e", [C.E_HQ * rows, C.E_HD_RAW], ttnn.bfloat16)
        self.ks_e = scratch("de/ks_e", [rows, C.E_NKV * TILE], ttnn.bfloat16)
        self.vs_e = scratch("de/vs_e", [rows, C.E_NKV * TILE], ttnn.bfloat16)

    def upload_step_schedule(self, num_steps: int, dt: Optional[float] = None) -> None:
        """Recompute & upload precomputed AdaRMSNorm modulation table for runtime ``(num_steps, dt)``."""
        import ttnn

        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        tab = self.weights.precompute_step_mod_table(int(num_steps), dt)  # [num_steps, 206, 1024]
        full = torch.zeros(C.MAX_NUM_STEPS, MOD_VECS_PER_STEP, C.E_D, TILE, TILE, dtype=torch.bfloat16)
        # Broadcast each [1024] vector to [32, 32, 32] tiles (row-broadcast)
        bcast = tab.to(torch.bfloat16).reshape(int(num_steps), MOD_VECS_PER_STEP, C.E_D, 1, TILE).expand(
            -1, -1, -1, TILE, TILE
        )
        full[: int(num_steps)] = bcast
        host = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.mod_tab)


class DM05ExpertProgram:
    """Persistent ``DM05_EXPERT`` stage for one compiled ``(PT, RT)`` pair and runtime ``(num_steps, dt)``."""

    def __init__(
        self,
        device,
        shared: DM05ExpertWeightsOnDevice,
        preset: C.DM05CompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.rt = preset.rt
        # Streaming KV K_ATTN worst-case arena: ~760 KB (leaves >200 KB headroom with 256 KB CB_ACT at RT=1)
        self.arena_bytes = 851_968 if self.rt == 1 else 786_432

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
        k_all,
        v_all,
        pmask,
        smask,
        cos_sl,
        sin_sl,
        cos_fu,
        sin_fu,
    ) -> List[int]:
        sh = self.shared
        addr = lambda t: int(t.buffer_address())
        return [
            int(num_steps),
            f32_bits(dt),
            addr(noise),
            addr(out),
            addr(sh.xt),
            addr(sh.xt16),
            addr(sh.q_e),
            addr(sh.ks_e),
            addr(sh.vs_e),
            addr(k_all),
            addr(v_all),
            addr(pmask),
            addr(smask),
            addr(cos_sl),
            addr(sin_sl),
            addr(cos_fu),
            addr(sin_fu),
            addr(sh.mod_tab),
            addr(sh.evec),
            addr(sh.b_in),
            addr(sh.b_out),
            addr(sh.consts),
            addr(sh.win),
            addr(sh.wout),
            *[addr(t) for t in sh.we],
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
        for idx in (CB_IN0, CB_W16, CB_S16, CB_Q, CB_KV, CB_MSK, CB_HEAD, CB_SS, CB_M, CB_OP, CB_PM, CB_O16):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_PART, CB_X32, CB_STAT, CB_PL, CB_D, CB_SCR, CB_O32):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(self.arena_bytes, CB_ARENA, bf16, self.arena_bytes))
        cbs.append(cbd(self.rt * C.E_I * T16, CB_ACT, bf16, T16))
        cbs.append(cbd(2 * self.rt * T32, CB_XRES, fp32, T32))
        cbs.append(cbd(self.rt * T32, CB_TMP, fp32, T32))
        cbs.append(cbd(self.rt * T32, CB_RSTD, fp32, T32))
        return cbs

    def program(
        self,
        *,
        num_steps: int,
        dt: float,
        noise,
        out,
        k_all,
        v_all,
        pmask,
        smask,
        cos_sl,
        sin_sl,
        cos_fu,
        sin_fu,
    ):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.shared.max_pt,
            self.rt,
            f32_bits(C.E_RMS_EPS),
            f32_bits(1.0 / float(C.E_HIDDEN)),
            f32_bits(1.0 / float(C.E_HD_RAW)),
            self.arena_bytes,
            *ttnn.TensorAccessorArgs(self.shared.xt).get_compile_time_args(),
        ]
        common = self._common_args(
            num_steps=num_steps,
            dt=dt,
            noise=noise,
            out=out,
            k_all=k_all,
            v_all=v_all,
            pmask=pmask,
            smask=smask,
            cos_sl=cos_sl,
            sin_sl=sin_sl,
            cos_fu=cos_fu,
            sin_fu=sin_fu,
        )
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [y * self.ncol + x]

        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_S32, CB_PART, CB_PL, CB_XRES, CB_TMP, CB_RSTD):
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
                kernel_source=DE_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=DE_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=DE_KERNELS["trisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt_t,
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
        k_all,
        v_all,
        pmask,
        smask,
        cos_sl,
        sin_sl,
        cos_fu,
        sin_fu,
    ) -> List:
        sh = self.shared
        return [
            noise,
            out,
            k_all,
            v_all,
            pmask,
            smask,
            cos_sl,
            sin_sl,
            cos_fu,
            sin_fu,
            sh.xt,
            sh.xt16,
            sh.q_e,
            sh.ks_e,
            sh.vs_e,
            sh.mod_tab,
            sh.evec,
            sh.b_in,
            sh.b_out,
            sh.consts,
            sh.win,
            sh.wout,
            *sh.we,
        ]

    def run(
        self,
        *,
        num_steps: int,
        dt: float,
        noise,
        out,
        k_all,
        v_all,
        pmask,
        smask,
        cos_sl,
        sin_sl,
        cos_fu,
        sin_fu,
    ) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(
                noise=noise,
                out=out,
                k_all=k_all,
                v_all=v_all,
                pmask=pmask,
                smask=smask,
                cos_sl=cos_sl,
                sin_sl=sin_sl,
                cos_fu=cos_fu,
                sin_fu=sin_fu,
            ),
            self.program(
                num_steps=num_steps,
                dt=dt,
                noise=noise,
                out=out,
                k_all=k_all,
                v_all=v_all,
                pmask=pmask,
                smask=smask,
                cos_sl=cos_sl,
                sin_sl=sin_sl,
                cos_fu=cos_fu,
                sin_fu=sin_fu,
            ),
        )
