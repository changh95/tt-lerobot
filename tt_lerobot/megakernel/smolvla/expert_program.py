"""Stage 3 (``SMOL_EXPERT``) host driver: Fused-RMSNorm 5-op/layer engine with permanent L1 residual."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from tt_lerobot.megakernel.common import (
    N_DRAM_BANKS,
    PersistentBufferRegistry,
    TILE,
    f32_bits,
    upload_bank_striped_arena,
)
from . import config as C
from .vision_program import make_constants_tensor
from .weights import SmolVLAFoldedWeights, row_bcast_tiles, w_tiles

KDIR = Path(__file__).resolve().parent / "kernels"
SE_KERNELS = {r: str(KDIR / f"se_{r}.cpp") for r in ("ncrisc", "brisc", "trisc")}

# Must match se_defs.hpp
CB_IN0, CB_W8, CB_S16, CB_S32, CB_PART = 0, 1, 2, 3, 4
CB_O16, CB_O32, CB_X32, CB_W16 = 5, 6, 7, 8
CB_Q, CB_KV, CB_MSK, CB_SS, CB_M, CB_PL, CB_OP, CB_PM, CB_D = 9, 10, 11, 12, 13, 14, 15, 16, 17
CB_CONST, CB_SYNC, CB_OPD, CB_ARENA = 18, 19, 20, 21
CB_XN, CB_CTX, CB_HDOWN, CB_XRES, CB_RSTD, CB_STAT = 22, 23, 24, 25, 26, 27
OPD_BYTES = 256
SYNC_BYTES = 32 * 16
T8, T16, T32 = 1088, 2048, 4096
ARENA_BYTES = 229_376  # 224 KB


def pack_direct_regions(regions: Sequence[List[torch.Tensor]], *, dtype=torch.float32) -> torch.Tensor:
    bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(N_DRAM_BANKS)]
    for items in regions:
        n_items = len(items)
        t_item = items[0].shape[0]
        slots = (n_items + N_DRAM_BANKS - 1) // N_DRAM_BANKS
        buf = torch.zeros(N_DRAM_BANKS, slots, t_item, TILE, TILE, dtype=dtype)
        for g, ten in enumerate(items):
            buf[g % N_DRAM_BANKS, g // N_DRAM_BANKS] = ten.to(dtype)
        for b in range(N_DRAM_BANKS):
            bank_chunks[b].append(buf[b].reshape(-1, TILE, TILE))
    return torch.stack([torch.cat(bank_chunks[b], dim=0) for b in range(N_DRAM_BANKS)], dim=0)


class SmolExpertWeightsOnDevice:
    """Shared device weight arenas & scratch for Stage 3 across ALL prompt/action buckets & step counts."""

    def __init__(
        self,
        device,
        weights: SmolVLAFoldedWeights,
        max_rt: int,
        registry: PersistentBufferRegistry,
        consts: Optional[Any] = None,
    ) -> None:
        import ttnn

        self.device = device
        self.weights = weights
        self.max_rt = int(max_rt)
        dram = ttnn.DRAM_MEMORY_CONFIG

        wt_in1 = w_tiles(weights.w_fused_in)
        self.win1 = registry.register(
            "se/win1",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_in1[0:1, n] for n in range(C.E_D)]]), dtype=ttnn.bfloat16
            ),
        )
        wt_in2 = w_tiles(weights.w_mlp_out)
        self.win2 = registry.register(
            "se/win2",
            upload_bank_striped_arena(
                device, pack_direct_regions([[wt_in2[:, n] for n in range(C.E_D)]]), dtype=ttnn.bfloat16
            ),
        )
        wt_out = w_tiles(weights.w_action_out_folded)
        self.wout = registry.register(
            "se/wout",
            upload_bank_striped_arena(device, pack_direct_regions([[wt_out[:, 0]]]), dtype=ttnn.bfloat16),
        )

        self.we = []
        for l, lay in enumerate(weights.expert_layers):
            wt_qkv = w_tiles(lay.w_qkv)
            nh = C.E_HQ if lay.is_cross else (C.E_HQ + 2 * C.E_HKV)
            qkv_items = []
            for h in range(nh):
                item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                item[0::2] = wt_qkv[:, 2 * h]
                item[1::2] = wt_qkv[:, 2 * h + 1]
                qkv_items.append(item)
            wt_o = w_tiles(lay.w_o)
            o_items = [wt_o[:, n] for n in range(C.E_D)]
            wt_gu = w_tiles(lay.w_gu)
            gu_items = []
            for p in range(C.E_I):
                item = torch.empty(2 * C.E_D, TILE, TILE, dtype=torch.float32)
                item[0::2] = wt_gu[:, p]
                item[1::2] = wt_gu[:, C.E_I + p]
                gu_items.append(item)
            wt_dn = w_tiles(lay.w_down)
            dn_items = [wt_dn[kg * 16 : (kg + 1) * 16, n] for kg in range(4) for n in range(C.E_D)]
            arena = pack_direct_regions([qkv_items, o_items, gu_items, dn_items], dtype=torch.float32)
            self.we.append(registry.register(f"se/we_{l}", upload_bank_striped_arena(device, arena, dtype=ttnn.bfloat8_b)))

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

        self.b_mlp_out = up_bf16("se/b_mlp_out", row_bcast_tiles(weights.b_mlp_out).reshape(-1, TILE))
        self.b_out = up_bf16("se/b_out", row_bcast_tiles(weights.b_action_out).reshape(TILE, TILE))
        self.step_bias = up_bf16(
            "se/step_bias",
            torch.zeros(C.MAX_NUM_STEPS * C.E_D * TILE, TILE, dtype=torch.bfloat16),
        )
        self.consts = consts if consts is not None else registry.register("se/consts", make_constants_tensor(device))

        def scratch(name: str, shape: List[int], dtype):
            return registry.register(
                name,
                ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, dram),
            )

        rows = self.max_rt * TILE
        self.xt = scratch("se/xt", [rows, TILE], ttnn.float32)
        self.xt16 = scratch("se/xt16", [rows, TILE], ttnn.bfloat16)
        self.q_e = scratch("se/q_e", [C.E_HQ * rows, 64], ttnn.bfloat16)
        self.ks_e = scratch("se/ks_e", [rows, 320], ttnn.bfloat16)
        self.vs_e = scratch("se/vs_e", [rows, 320], ttnn.bfloat16)

    def upload_step_schedule(self, num_steps: int, dt: Optional[float] = None) -> None:
        import ttnn

        if not 1 <= int(num_steps) <= C.MAX_NUM_STEPS:
            raise ValueError(f"num_steps={num_steps} outside 1..{C.MAX_NUM_STEPS}")
        bf = self.weights.step_fused_biases(num_steps, dt)
        full = torch.zeros(C.MAX_NUM_STEPS, C.E_D, TILE, TILE, dtype=torch.bfloat16)
        for s in range(num_steps):
            full[s] = row_bcast_tiles(bf[s]).to(torch.bfloat16)
        host = ttnn.from_torch(full.reshape(-1, TILE).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.step_bias)


class SmolExpertProgram:
    """Persistent ``SMOL_EXPERT`` stage for one compiled ``(PT, RT)`` pair and runtime ``(num_steps, dt)``."""

    def __init__(
        self,
        device,
        shared: SmolExpertWeightsOnDevice,
        preset: C.SmolVLACompiledPreset,
    ) -> None:
        import ttnn

        self.device = device
        self.shared = shared
        self.preset = preset
        self.ncol = preset.grid_x
        self.pt = preset.pt
        self.rt = preset.rt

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
        smask,
        cos_ev,
        sin_ev,
        cos_od,
        sin_od,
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
            addr(sh.xt16),
            addr(sh.q_e),
            addr(sh.ks_e),
            addr(sh.vs_e),
            addr(pmask),
            addr(smask),
            addr(cos_ev),
            addr(sin_ev),
            addr(cos_od),
            addr(sin_od),
            addr(sh.step_bias),
            addr(sh.b_mlp_out),
            addr(sh.b_out),
            addr(sh.consts),
            addr(sh.win1),
            addr(sh.win2),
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
        for idx in (CB_IN0, CB_S16, CB_O16, CB_Q, CB_KV, CB_MSK, CB_SS, CB_M, CB_OP, CB_PM):
            cbs.append(cbd(T16, idx, bf16, T16))
        for idx in (CB_S32, CB_PART, CB_O32, CB_X32, CB_PL, CB_D):
            cbs.append(cbd(T32, idx, fp32, T32))
        cbs.append(cbd(ARENA_BYTES, CB_ARENA, bf16, ARENA_BYTES))
        cbs.append(cbd(self.rt * C.E_D * T16, CB_XN, bf16, T16))
        cbs.append(cbd(self.rt * C.E_NQ * T16, CB_CTX, bf16, T16))
        cbs.append(cbd(self.rt * C.E_I * T16, CB_HDOWN, bf16, T16))
        cbs.append(cbd(self.rt * T32, CB_XRES, fp32, T32))
        cbs.append(cbd(self.rt * T32, CB_RSTD, fp32, T32))
        cbs.append(cbd(C.E_D * self.rt * T32, CB_STAT, fp32, T32))
        return cbs

    def program(
        self,
        *,
        num_steps: int,
        dt: float,
        noise,
        out,
        pmask,
        smask,
        cos_ev,
        sin_ev,
        cos_od,
        sin_od,
        k_caches: Sequence,
        v_caches: Sequence,
    ):
        import ttnn

        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.ncol - 1, 9))])
        ct = [
            self.pt,
            self.rt,
            f32_bits(C.E_RMS_EPS),
            f32_bits(1.0 / float(C.E_HIDDEN_RAW)),
            ARENA_BYTES,
            *ttnn.TensorAccessorArgs(self.shared.xt).get_compile_time_args(),
        ]
        common = self._common_args(
            num_steps=num_steps,
            dt=dt,
            noise=noise,
            out=out,
            pmask=pmask,
            smask=smask,
            cos_ev=cos_ev,
            sin_ev=sin_ev,
            cos_od=cos_od,
            sin_od=sin_od,
            k_caches=k_caches,
            v_caches=v_caches,
        )
        rt = ttnn.RuntimeArgs()
        rt_t = ttnn.RuntimeArgs()
        for x in range(self.ncol):
            for y in range(10):
                rt[x][y] = self._core_args(x, y)
                rt_t[x][y] = [y * self.ncol + x]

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

        defines = [
            ("SMOL_NCOL", str(self.ncol)),
            ("SMOL_MM_FID", str(self.preset.mm_fidelity)),
            ("SMOL_ATT_FID", str(self.preset.att_fidelity)),
        ]
        fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=SE_KERNELS["ncrisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=SE_KERNELS["brisc"],
                source_type=fp,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=common,
                defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=SE_KERNELS["trisc"],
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
        pmask,
        smask,
        cos_ev,
        sin_ev,
        cos_od,
        sin_od,
        k_caches: Sequence,
        v_caches: Sequence,
    ) -> List:
        sh = self.shared
        return [
            noise,
            out,
            pmask,
            smask,
            cos_ev,
            sin_ev,
            cos_od,
            sin_od,
            sh.xt,
            sh.xt16,
            sh.q_e,
            sh.ks_e,
            sh.vs_e,
            sh.step_bias,
            sh.b_mlp_out,
            sh.b_out,
            sh.consts,
            sh.win1,
            sh.win2,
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
        smask,
        cos_ev,
        sin_ev,
        cos_od,
        sin_od,
        k_caches: Sequence,
        v_caches: Sequence,
    ) -> None:
        import ttnn

        ttnn.generic_op(
            self.io_tensors(
                noise=noise,
                out=out,
                pmask=pmask,
                smask=smask,
                cos_ev=cos_ev,
                sin_ev=sin_ev,
                cos_od=cos_od,
                sin_od=sin_od,
                k_caches=k_caches,
                v_caches=v_caches,
            ),
            self.program(
                num_steps=num_steps,
                dt=dt,
                noise=noise,
                out=out,
                pmask=pmask,
                smask=smask,
                cos_ev=cos_ev,
                sin_ev=sin_ev,
                cos_od=cos_od,
                sin_od=sin_od,
                k_caches=k_caches,
                v_caches=v_caches,
            ),
        )
